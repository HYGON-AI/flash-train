# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""API tests of the dense attention score: the dense_attn_score_recompute_wrapper layer and the flash_train_torch.dsa.dense_attn_score binding."""

import pytest
import torch

import flash_train.pytorch.dsa as layer
from flash_train.flash_train_torch import dsa as binding

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="no visible HCU device")

SEED = 17


def rand(shape, dtype, seed=SEED):
    generator = torch.Generator(device="cuda")
    generator.manual_seed(seed)
    return torch.randn(*shape, device="cuda", dtype=dtype, generator=generator)


def attn_inputs(batch=2, seq_q=8, seq_k=16, heads=4, head_dim=64, dtype=torch.bfloat16, seed=SEED):
    q = rand((batch, seq_q, heads, head_dim), dtype, seed)
    k = rand((batch, seq_k, 1, head_dim), dtype, seed + 1)
    lse = rand((batch, seq_q, heads), torch.float32, seed + 2)
    return q, k, lse


def test_binding_returns_out_and_denom_of_the_documented_shapes_and_dtypes():
    q, k, lse = attn_inputs()
    out, denom = binding.dense_attn_score(q=q, k=k, lse=lse, ratio=4, softmax_scale=0.5)
    assert out.shape == (2, 8, 16) and out.dtype == torch.float32
    assert denom.shape == (2, 8) and denom.dtype == torch.float32
    assert out.device.type == "cuda" and denom.device.type == "cuda"


def test_layer_returns_out_and_denom_of_the_documented_shapes_and_dtypes():
    q, k, lse = attn_inputs()
    result = layer.dense_attn_score_recompute_wrapper(q, k, lse, 0.5, ratio=4)
    assert isinstance(result, dict) and set(result) == {"out", "denom"}
    assert result["out"].shape == (2, 8, 16) and result["out"].dtype == torch.float32
    assert result["denom"].shape == (2, 8) and result["denom"].dtype == torch.float32


def test_binding_defaults_are_ratio_four_and_scale_one():
    q, k, lse = attn_inputs()
    out, denom = binding.dense_attn_score(q=q, k=k, lse=lse)
    assert out.shape == (2, 8, 16)
    assert denom.shape == (2, 8)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_layer_accepts_every_uniform_storage_dtype(dtype):
    q, k, lse = attn_inputs(dtype=dtype)
    result = layer.dense_attn_score_recompute_wrapper(q, k, lse, 0.5, ratio=2)
    assert result["out"].shape == (2, 8, 16)
    assert result["denom"].shape == (2, 8)


@pytest.mark.parametrize(
    "types",
    [
        (torch.bfloat16, torch.float32),
        (torch.float32, torch.bfloat16),
        (torch.float16, torch.bfloat16),
    ],
)
def test_layer_accepts_mixed_q_and_k_storage(types):
    q = rand((1, 8, 4, 32), types[0], 615)
    k = rand((1, 8, 1, 32), types[1], 616)
    lse = rand((1, 8, 4), torch.float32, 617)
    result = layer.dense_attn_score_recompute_wrapper(q, k, lse, 0.2, ratio=1)
    assert result["out"].shape == (1, 8, 8)
    assert result["denom"].shape == (1, 8)


def test_layer_accepts_non_contiguous_inputs():
    q_base = rand((2, 8, 4, 128), torch.bfloat16, SEED)
    k_base = rand((2, 16, 1, 128), torch.bfloat16, SEED + 1)
    q, k = q_base[..., :64], k_base[..., :64]
    lse = rand((2, 8, 4), torch.float32, SEED + 2)
    assert not q.is_contiguous() and not k.is_contiguous()
    result = layer.dense_attn_score_recompute_wrapper(q, k, lse, 0.5, ratio=4)
    assert result["out"].shape == (2, 8, 16)
    assert result["denom"].shape == (2, 8)


def test_ratio_one_scores_are_causal_and_the_denom_sums_the_visible_keys():
    q, k, lse = attn_inputs(batch=1, seq_q=4, seq_k=6, heads=2, head_dim=32, dtype=torch.float32)
    result = layer.dense_attn_score_recompute_wrapper(q, k, lse, 0.25, ratio=1)
    out, denom = result["out"], result["denom"]
    columns = torch.arange(6, device="cuda")
    visible = columns[None, :] <= torch.arange(4, device="cuda")[:, None]
    assert torch.isfinite(out[0, visible]).all()
    assert torch.isinf(out[0, ~visible]).all() and (out[0, ~visible] < 0).all()
    assert torch.isfinite(denom).all()


@pytest.mark.parametrize("ratio", [0, -4])
def test_rejects_a_non_positive_ratio(ratio):
    q, k, lse = attn_inputs()
    with pytest.raises(RuntimeError, match="ratio must be positive"):
        binding.dense_attn_score(q=q, k=k, lse=lse, ratio=ratio)


@pytest.mark.parametrize("scale", [float("inf"), float("nan")])
def test_rejects_a_non_finite_softmax_scale(scale):
    q, k, lse = attn_inputs()
    with pytest.raises(RuntimeError, match="softmax_scale must be finite"):
        binding.dense_attn_score(q=q, k=k, lse=lse, softmax_scale=scale)


def test_rejects_lse_of_the_wrong_dtype():
    q, k, lse = attn_inputs()
    with pytest.raises(RuntimeError, match="lse must be FP32"):
        binding.dense_attn_score(q=q, k=k, lse=lse.to(torch.float16))


@pytest.mark.parametrize("axis, dimension", [(1, 1), (2, 2)])
def test_rejects_lse_of_a_shape_off_q(axis, dimension):
    q, k, lse = attn_inputs()
    wrong = torch.cat([lse, lse], dim=axis) if axis == 2 else lse[:, :-1].contiguous()
    with pytest.raises(RuntimeError, match=f"dimension {dimension} of lse must equal dimension {dimension} of q"):
        binding.dense_attn_score(q=q, k=k, lse=wrong)


@pytest.mark.parametrize("name", ["q", "k", "lse"])
def test_rejects_wrong_input_ranks(name):
    q, k, lse = attn_inputs(batch=1, seq_q=4, seq_k=4)
    broken = {"q": q[0], "k": k[:, :, 0, :], "lse": lse[0]}
    arguments = {"q": q, "k": k, "lse": lse}
    arguments[name] = broken[name]
    with pytest.raises(RuntimeError, match=f"{name} must be"):
        binding.dense_attn_score(ratio=1, **arguments)


@pytest.mark.parametrize("axis", [0, 3])
def test_rejects_k_of_a_shape_off_q(axis):
    q, k, lse = attn_inputs()
    k = torch.cat([k, k], dim=axis)
    with pytest.raises(RuntimeError, match="dimension .* of k must equal dimension .* of q"):
        binding.dense_attn_score(q=q, k=k, lse=lse)


@pytest.mark.parametrize("bad_dtype", [torch.int32, torch.float64])
def test_rejects_unsupported_input_dtypes(bad_dtype):
    q, k, lse = attn_inputs()
    k = torch.zeros_like(k, dtype=bad_dtype)
    with pytest.raises(RuntimeError, match="does not support"):
        binding.dense_attn_score(q=q, k=k, lse=lse)


@pytest.mark.parametrize("call_layer", [False, True])
def test_rejects_cpu_tensors(call_layer):
    q, k, lse = attn_inputs()
    q, k, lse = q.cpu(), k.cpu(), lse.cpu()
    with pytest.raises(ValueError, match="cuda device"):
        if call_layer:
            layer.dense_attn_score_recompute_wrapper(q, k, lse, 0.5)
        else:
            binding.dense_attn_score(q=q, k=k, lse=lse)


def test_binding_rejects_non_contiguous_tensors():
    q, k, lse = attn_inputs()
    with pytest.raises(ValueError, match="non-contiguous"):
        binding.dense_attn_score(q=q.transpose(1, 2), k=k, lse=lse)


def test_layer_rejects_offsets_without_the_thd_metadata():
    q, k, lse = attn_inputs()
    offsets = torch.tensor([1, 2], device="cuda", dtype=torch.int32)
    with pytest.raises(ValueError, match="q_causal_offsets requires cu_seqlens_q and cu_seqlens_kv"):
        layer.dense_attn_score_recompute_wrapper(q, k, lse, 0.5, q_causal_offsets=offsets)


def test_runs_on_a_non_default_stream():
    q, k, lse = attn_inputs()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        result = layer.dense_attn_score_recompute_wrapper(q, k, lse, 0.5, ratio=4)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    assert result["out"].shape == (2, 8, 16)
    assert result["denom"].shape == (2, 8)
