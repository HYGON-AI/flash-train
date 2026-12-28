# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""API tests of the indexer forward: the indexer_forward_wrapper layer and the flash_train_torch.dsa.indexer_fwd binding."""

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


def test_layer_returns_scores_of_the_documented_shape_and_dtype():
    q, k, w = indexer_inputs()
    result = layer.indexer_forward_wrapper(q, k, w, ratio=4, sm_scale=0.25)
    scores = result["scores"]
    assert isinstance(result, dict) and set(result) == {"scores"}
    assert scores.shape == (2, 8, 16)
    assert scores.dtype == torch.float32
    assert scores.device.type == "cuda"


def test_binding_returns_scores_of_the_documented_shape_and_dtype():
    q, k, w = indexer_inputs()
    scores = binding.indexer_fwd(q=q, k=k, w=w, ratio=4, sm_scale=0.25)
    assert scores.shape == (2, 8, 16)
    assert scores.dtype == torch.float32
    assert scores.device.type == "cuda"


def test_defaults_are_ratio_four_and_scale_one():
    q, k, w = indexer_inputs()
    scores = binding.indexer_fwd(q=q, k=k, w=w)
    assert scores.shape == (2, 8, 16)
    assert scores.dtype == torch.float32
    scores = layer.indexer_forward_wrapper(q, k, w)["scores"]
    assert scores.shape == (2, 8, 16)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_layer_accepts_every_uniform_storage_dtype(dtype):
    q, k, w = indexer_inputs(dtype=dtype)
    scores = layer.indexer_forward_wrapper(q, k, w, ratio=2, sm_scale=0.5)["scores"]
    assert scores.shape == (2, 8, 16)
    assert scores.dtype == torch.float32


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
    scores = layer.indexer_forward_wrapper(q, k, w, ratio=1, sm_scale=0.2)["scores"]
    assert scores.shape == (1, 8, 8)
    assert scores.dtype == torch.float32


def test_layer_accepts_non_contiguous_inputs():
    base = rand((2, 8, 4, 128), torch.bfloat16, SEED)
    q = base[..., :64]
    key_base = rand((2, 16, 1, 128), torch.bfloat16, SEED + 1)
    k = key_base[..., :64]
    w_base = rand((2, 8, 8), torch.bfloat16, SEED + 2)
    w = w_base[..., :4]
    assert not q.is_contiguous() and not k.is_contiguous() and not w.is_contiguous()
    scores = layer.indexer_forward_wrapper(q, k, w, ratio=4, sm_scale=0.25)["scores"]
    assert scores.shape == (2, 8, 16)
    assert scores.dtype == torch.float32


def test_ratio_one_scores_are_causal_over_the_keys():
    q, k, w = indexer_inputs(batch=1, seq_q=4, seq_k=6, heads=2, head_dim=32, dtype=torch.float32)
    scores = layer.indexer_forward_wrapper(q, k, w, ratio=1, sm_scale=0.25)["scores"]
    columns = torch.arange(6, device="cuda")
    visible = columns[None, :] <= torch.arange(4, device="cuda")[:, None]
    assert torch.isfinite(scores[0, visible]).all()
    assert torch.isinf(scores[0, ~visible]).all() and (scores[0, ~visible] < 0).all()


def test_a_zero_scale_is_valid_but_a_non_finite_scale_is_rejected():
    q, k, w = indexer_inputs()
    scores = layer.indexer_forward_wrapper(q, k, w, ratio=1, sm_scale=0.0)["scores"]
    assert scores.shape == (2, 8, 16)
    for scale in (float("inf"), float("nan")):
        with pytest.raises(RuntimeError, match="sm_scale must be finite"):
            layer.indexer_forward_wrapper(q, k, w, ratio=1, sm_scale=scale)


@pytest.mark.parametrize("call_layer", [False, True])
def test_rejects_cpu_tensors(call_layer):
    q, k, w = indexer_inputs()
    q, k, w = q.cpu(), k.cpu(), w.cpu()
    with pytest.raises(ValueError, match="cuda device"):
        if call_layer:
            layer.indexer_forward_wrapper(q, k, w, ratio=1)
        else:
            binding.indexer_fwd(q=q, k=k, w=w)


def test_binding_rejects_non_contiguous_tensors():
    q, k, w = indexer_inputs()
    with pytest.raises(ValueError, match="non-contiguous"):
        binding.indexer_fwd(q=q.transpose(1, 2), k=k, w=w)


@pytest.mark.parametrize("bad_dtype", [torch.int32, torch.float64])
def test_rejects_unsupported_input_dtypes(bad_dtype):
    q, k, w = indexer_inputs()
    k = torch.zeros_like(k, dtype=bad_dtype)
    with pytest.raises(RuntimeError, match="does not support"):
        binding.indexer_fwd(q=q, k=k, w=w)


@pytest.mark.parametrize("name", ["q", "k", "w"])
def test_rejects_wrong_input_ranks(name):
    q, k, w = indexer_inputs(batch=1, seq_q=4, seq_k=4)
    broken = {"q": q[0], "k": k[:, :, 0, :], "w": w[0]}
    arguments = {"q": q, "k": k, "w": w}
    arguments[name] = broken[name]
    with pytest.raises(RuntimeError, match=f"{name} must be"):
        binding.indexer_fwd(ratio=1, **arguments)


@pytest.mark.parametrize("axis", [0, 3])
def test_rejects_k_of_a_shape_off_q(axis):
    q, k, w = indexer_inputs()
    k = torch.cat([k, k], dim=axis)
    with pytest.raises(RuntimeError, match="dimension .* of k must equal dimension .* of q"):
        binding.indexer_fwd(q=q, k=k, w=w)


def test_rejects_w_of_a_shape_off_q():
    q, k, w = indexer_inputs()
    wrong_w = torch.cat([w, w], dim=2)
    with pytest.raises(RuntimeError, match="dimension 2 of w must equal dimension 2 of q"):
        binding.indexer_fwd(q=q, k=k, w=wrong_w)


@pytest.mark.parametrize("ratio", [0, -4])
def test_rejects_a_non_positive_ratio(ratio):
    q, k, w = indexer_inputs()
    with pytest.raises(RuntimeError, match="ratio must be positive"):
        binding.indexer_fwd(q=q, k=k, w=w, ratio=ratio)


def test_runs_on_a_non_default_stream():
    q, k, w = indexer_inputs()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        scores = layer.indexer_forward_wrapper(q, k, w, ratio=4, sm_scale=0.25)["scores"]
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    assert scores.shape == (2, 8, 16)
    assert scores.dtype == torch.float32
