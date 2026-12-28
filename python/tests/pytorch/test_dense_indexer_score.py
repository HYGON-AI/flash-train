# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""API tests of the dense indexer score: the dense_indexer_score_recompute_wrapper layer and the flash_train_torch.dsa.dense_indexer_score binding."""

import pytest
import torch

import flash_train.pytorch.dsa as layer
from flash_train.flash_train_torch import dsa as binding

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="no visible HCU device")

SEED = 11


def rand(shape, dtype, seed=SEED):
    generator = torch.Generator(device="cuda")
    generator.manual_seed(seed)
    return torch.randn(*shape, device="cuda", dtype=dtype, generator=generator)


def indexer_inputs(batch=2, seq_q=8, seq_k=16, heads=4, head_dim=64, dtype=torch.bfloat16, seed=SEED):
    return (
        rand((batch, seq_q, heads, head_dim), dtype, seed),
        rand((batch, seq_k, 1, head_dim), dtype, seed + 1),
        rand((batch, seq_q, heads), dtype, seed + 2),
    )


def test_binding_returns_out_and_denom_of_the_documented_shapes_and_dtypes():
    q, k, w = indexer_inputs()
    out, denom = binding.dense_indexer_score(q=q, k=k, w=w, ratio=4, sm_scale=0.25)
    assert out.shape == (2, 8, 16) and out.dtype == torch.float32
    assert denom.shape == (2, 8) and denom.dtype == torch.float32
    assert out.device.type == "cuda" and denom.device.type == "cuda"


def test_layer_returns_out_and_denom_of_the_documented_shapes_and_dtypes():
    q, k, w = indexer_inputs()
    result = layer.dense_indexer_score_recompute_wrapper(q, k, w, ratio=4, sm_scale=0.25)
    assert isinstance(result, dict) and set(result) == {"out", "denom"}
    assert result["out"].shape == (2, 8, 16) and result["out"].dtype == torch.float32
    assert result["denom"].shape == (2, 8) and result["denom"].dtype == torch.float32


def test_binding_defaults_are_ratio_four_and_scale_one():
    q, k, w = indexer_inputs()
    out, denom = binding.dense_indexer_score(q=q, k=k, w=w)
    assert out.shape == (2, 8, 16)
    assert denom.shape == (2, 8)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_layer_accepts_every_uniform_storage_dtype(dtype):
    q, k, w = indexer_inputs(dtype=dtype)
    result = layer.dense_indexer_score_recompute_wrapper(q, k, w, ratio=2, sm_scale=0.5)
    assert result["out"].shape == (2, 8, 16)
    assert result["denom"].shape == (2, 8)


@pytest.mark.parametrize(
    "types",
    [
        (torch.bfloat16, torch.float32, torch.bfloat16),
        (torch.float32, torch.bfloat16, torch.float32),
        (torch.float16, torch.bfloat16, torch.float32),
        (torch.bfloat16, torch.float16, torch.float16),
    ],
)
def test_layer_accepts_mixed_storage(types):
    q = rand((1, 8, 4, 32), types[0], 615)
    k = rand((1, 8, 1, 32), types[1], 616)
    w = rand((1, 8, 4), types[2], 617)
    result = layer.dense_indexer_score_recompute_wrapper(q, k, w, ratio=1, sm_scale=0.2)
    assert result["out"].shape == (1, 8, 8)
    assert result["denom"].shape == (1, 8)


def test_layer_accepts_non_contiguous_inputs():
    q_base = rand((2, 8, 4, 128), torch.bfloat16, SEED)
    k_base = rand((2, 16, 1, 128), torch.bfloat16, SEED + 1)
    w_base = rand((2, 8, 8), torch.bfloat16, SEED + 2)
    q, k, w = q_base[..., :64], k_base[..., :64], w_base[..., :4]
    assert not q.is_contiguous() and not k.is_contiguous() and not w.is_contiguous()
    result = layer.dense_indexer_score_recompute_wrapper(q, k, w, ratio=4, sm_scale=0.25)
    assert result["out"].shape == (2, 8, 16)
    assert result["denom"].shape == (2, 8)


def test_ratio_one_scores_are_causal_over_the_keys():
    q, k, w = indexer_inputs(batch=1, seq_q=4, seq_k=6, heads=2, head_dim=32, dtype=torch.float32)
    result = layer.dense_indexer_score_recompute_wrapper(q, k, w, ratio=1, sm_scale=0.25)
    out, denom = result["out"], result["denom"]
    columns = torch.arange(6, device="cuda")
    visible = columns[None, :] <= torch.arange(4, device="cuda")[:, None]
    assert torch.isfinite(out[0, visible]).all()
    assert torch.isinf(out[0, ~visible]).all() and (out[0, ~visible] < 0).all()
    assert torch.isfinite(denom).all()


def test_a_zero_scale_is_valid_but_a_non_finite_scale_is_rejected():
    q, k, w = indexer_inputs()
    result = layer.dense_indexer_score_recompute_wrapper(q, k, w, ratio=1, sm_scale=0.0)
    assert result["out"].shape == (2, 8, 16)
    for scale in (float("inf"), float("nan")):
        with pytest.raises(RuntimeError, match="sm_scale must be finite"):
            layer.dense_indexer_score_recompute_wrapper(q, k, w, ratio=1, sm_scale=scale)


@pytest.mark.parametrize("ratio", [0, -4])
def test_rejects_a_non_positive_ratio(ratio):
    q, k, w = indexer_inputs()
    with pytest.raises(RuntimeError, match="ratio must be positive"):
        binding.dense_indexer_score(q=q, k=k, w=w, ratio=ratio)


@pytest.mark.parametrize("name", ["q", "k", "w"])
def test_rejects_wrong_input_ranks(name):
    q, k, w = indexer_inputs(batch=1, seq_q=4, seq_k=4)
    broken = {"q": q[0], "k": k[:, :, 0, :], "w": w[0]}
    arguments = {"q": q, "k": k, "w": w}
    arguments[name] = broken[name]
    with pytest.raises(RuntimeError, match=f"{name} must be"):
        binding.dense_indexer_score(ratio=1, **arguments)


@pytest.mark.parametrize("axis", [0, 3])
def test_rejects_k_of_a_shape_off_q(axis):
    q, k, w = indexer_inputs()
    k = torch.cat([k, k], dim=axis)
    with pytest.raises(RuntimeError, match="dimension .* of k must equal dimension .* of q"):
        binding.dense_indexer_score(q=q, k=k, w=w)


def test_rejects_w_of_a_shape_off_q():
    q, k, w = indexer_inputs()
    wrong_w = torch.cat([w, w], dim=2)
    with pytest.raises(RuntimeError, match="dimension 2 of w must equal dimension 2 of q"):
        binding.dense_indexer_score(q=q, k=k, w=wrong_w)


@pytest.mark.parametrize("bad_dtype", [torch.int32, torch.float64])
def test_rejects_unsupported_input_dtypes(bad_dtype):
    q, k, w = indexer_inputs()
    k = torch.zeros_like(k, dtype=bad_dtype)
    with pytest.raises(RuntimeError, match="does not support"):
        binding.dense_indexer_score(q=q, k=k, w=w)


@pytest.mark.parametrize("call_layer", [False, True])
def test_rejects_cpu_tensors(call_layer):
    q, k, w = indexer_inputs()
    q, k, w = q.cpu(), k.cpu(), w.cpu()
    with pytest.raises(ValueError, match="cuda device"):
        if call_layer:
            layer.dense_indexer_score_recompute_wrapper(q, k, w)
        else:
            binding.dense_indexer_score(q=q, k=k, w=w)


def test_binding_rejects_non_contiguous_tensors():
    q, k, w = indexer_inputs()
    with pytest.raises(ValueError, match="non-contiguous"):
        binding.dense_indexer_score(q=q.transpose(1, 2), k=k, w=w)


def test_layer_rejects_offsets_without_the_thd_metadata():
    q, k, w = indexer_inputs()
    offsets = torch.tensor([1, 2], device="cuda", dtype=torch.int32)
    with pytest.raises(ValueError, match="q_causal_offsets requires cu_seqlens_q and cu_seqlens_kv"):
        layer.dense_indexer_score_recompute_wrapper(q, k, w, q_causal_offsets=offsets)


def test_runs_on_a_non_default_stream():
    q, k, w = indexer_inputs()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        result = layer.dense_indexer_score_recompute_wrapper(q, k, w, ratio=4, sm_scale=0.25)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    assert result["out"].shape == (2, 8, 16)
    assert result["denom"].shape == (2, 8)
