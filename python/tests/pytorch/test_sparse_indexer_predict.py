# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""API tests of the sparse indexer predict: the sparse_indexer_score_recompute_wrapper layer and the flash_train_torch.dsa.sparse_indexer_predict binding."""

import pytest
import torch

import flash_train.pytorch.dsa as layer
from flash_train.flash_train_torch import dsa as binding

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="no visible HCU device")

SEED = 3


def rand(shape, dtype, seed=SEED):
    generator = torch.Generator(device="cuda")
    generator.manual_seed(seed)
    return torch.randn(*shape, device="cuda", dtype=dtype, generator=generator)


def predict_inputs(batch=2, seq_q=8, seq_k=16, heads=4, head_dim=64, topk=6, dtype=torch.bfloat16, seed=SEED):
    generator = torch.Generator(device="cuda")
    generator.manual_seed(seed + 3)
    topk_idxs = torch.randint(0, seq_k, (batch, seq_q, topk), device="cuda", generator=generator, dtype=torch.int32)
    return (
        rand((batch, seq_q, heads, head_dim), dtype, seed),
        rand((batch, seq_k, head_dim), dtype, seed + 1),
        rand((batch, seq_q, heads), dtype, seed + 2),
        topk_idxs,
    )


def test_binding_returns_predict_of_the_documented_shape_and_dtype():
    q, k, w, topk_idxs = predict_inputs()
    predict = binding.sparse_indexer_predict(q=q, k=k, w=w, topk_idxs=topk_idxs, softmax_scale=1.0)
    assert predict.shape == (2, 8, 6)
    assert predict.dtype == torch.float32
    assert predict.device.type == "cuda"


def test_layer_returns_predict_of_the_documented_shape_and_dtype():
    q, k, w, topk_idxs = predict_inputs()
    result = layer.sparse_indexer_score_recompute_wrapper(q, k, w, topk_idxs, sm_scale=1.0)
    assert isinstance(result, dict) and set(result) == {"predict"}
    assert result["predict"].shape == (2, 8, 6)
    assert result["predict"].dtype == torch.float32


def test_predict_is_a_softmax_over_the_selected_entries():
    q, k, w, topk_idxs = predict_inputs(dtype=torch.float32)
    predict = binding.sparse_indexer_predict(q=q, k=k, w=w, topk_idxs=topk_idxs, softmax_scale=0.25)
    totals = predict.sum(dim=-1)
    assert torch.allclose(totals, torch.ones_like(totals), rtol=1e-3, atol=1e-3)


@pytest.mark.parametrize("global_indices", [False, True])
def test_the_global_indices_flag_is_accepted(global_indices):
    q, k, w, topk_idxs = predict_inputs()
    result = layer.sparse_indexer_score_recompute_wrapper(
        q, k, w, topk_idxs, sm_scale=1.0, topk_indices_global=global_indices
    )
    assert result["predict"].shape == (2, 8, 6)
    predict = binding.sparse_indexer_predict(
        q=q, k=k, w=w, topk_idxs=topk_idxs, softmax_scale=1.0, topk_indices_global=global_indices
    )
    assert predict.shape == (2, 8, 6)


def test_layer_takes_sm_scale_and_the_softmax_scale_override():
    q, k, w, topk_idxs = predict_inputs()
    through_sm_scale = layer.sparse_indexer_score_recompute_wrapper(q, k, w, topk_idxs, sm_scale=0.25)
    assert through_sm_scale["predict"].shape == (2, 8, 6)
    through_softmax_scale = layer.sparse_indexer_score_recompute_wrapper(q, k, w, topk_idxs, softmax_scale=0.5)
    assert through_softmax_scale["predict"].shape == (2, 8, 6)


def test_binding_defaults_are_scale_one_and_local_indices():
    q, k, w, topk_idxs = predict_inputs()
    predict = binding.sparse_indexer_predict(q=q, k=k, w=w, topk_idxs=topk_idxs)
    assert predict.shape == (2, 8, 6)
    assert predict.dtype == torch.float32


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_layer_accepts_every_uniform_storage_dtype(dtype):
    q, k, w, topk_idxs = predict_inputs(dtype=dtype)
    result = layer.sparse_indexer_score_recompute_wrapper(q, k, w, topk_idxs, sm_scale=0.5)
    assert result["predict"].shape == (2, 8, 6)


def test_layer_accepts_non_contiguous_inputs():
    q_base = rand((2, 8, 4, 128), torch.bfloat16, SEED)
    k_base = rand((2, 16, 128), torch.bfloat16, SEED + 1)
    w_base = rand((2, 8, 8), torch.bfloat16, SEED + 2)
    q, k, w = q_base[..., :64], k_base[..., :64], w_base[..., :4]
    assert not q.is_contiguous() and not k.is_contiguous() and not w.is_contiguous()
    _, _, _, topk_idxs = predict_inputs()
    result = layer.sparse_indexer_score_recompute_wrapper(q, k, w, topk_idxs, sm_scale=1.0)
    assert result["predict"].shape == (2, 8, 6)


def test_rejects_k_of_the_wrong_rank():
    q, k, w, topk_idxs = predict_inputs()
    wide_k = rand((2, 16, 1, 64), torch.bfloat16, SEED + 4)
    with pytest.raises(RuntimeError, match="k must be"):
        binding.sparse_indexer_predict(q=q, k=wide_k, w=w, topk_idxs=topk_idxs)


def test_rejects_topk_idxs_of_the_wrong_dtype():
    q, k, w, topk_idxs = predict_inputs()
    with pytest.raises(RuntimeError, match="topk_indices must be INT32"):
        binding.sparse_indexer_predict(q=q, k=k, w=w, topk_idxs=topk_idxs.to(torch.int64))


def test_rejects_an_empty_selection():
    q, k, w, _ = predict_inputs()
    empty = torch.zeros((2, 8, 0), device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="dimension 2 of topk_indices must be positive"):
        binding.sparse_indexer_predict(q=q, k=k, w=w, topk_idxs=empty)


def test_rejects_topk_idxs_of_a_shape_off_q():
    q, k, w, topk_idxs = predict_inputs()
    wrong_rows = torch.zeros((2, 6, 6), device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="dimension 1 of topk_indices must equal dimension 1 of q"):
        binding.sparse_indexer_predict(q=q, k=k, w=w, topk_idxs=wrong_rows)


def test_rejects_k_of_a_shape_off_q():
    q, k, w, topk_idxs = predict_inputs()
    wrong_batch = rand((1, 16, 64), torch.bfloat16, SEED + 4)
    with pytest.raises(RuntimeError, match="dimension 0 of k must equal dimension 0 of q"):
        binding.sparse_indexer_predict(q=q, k=wrong_batch, w=w, topk_idxs=topk_idxs)


def test_rejects_w_of_a_shape_off_q():
    q, k, w, topk_idxs = predict_inputs()
    wrong_w = rand((2, 8, 8), torch.bfloat16, SEED + 4)
    with pytest.raises(RuntimeError, match="dimension 2 of w must equal dimension 2 of q"):
        binding.sparse_indexer_predict(q=q, k=k, w=wrong_w, topk_idxs=topk_idxs)


def test_rejects_q_of_the_wrong_rank():
    q, k, w, topk_idxs = predict_inputs()
    with pytest.raises(RuntimeError, match="q must be"):
        binding.sparse_indexer_predict(q=q[0], k=k, w=w, topk_idxs=topk_idxs)


@pytest.mark.parametrize("scale", [float("inf"), float("nan")])
def test_rejects_a_non_finite_scale(scale):
    q, k, w, topk_idxs = predict_inputs()
    with pytest.raises(RuntimeError, match="sm_scale must be finite"):
        binding.sparse_indexer_predict(q=q, k=k, w=w, topk_idxs=topk_idxs, softmax_scale=scale)


@pytest.mark.parametrize("bad_dtype", [torch.int32, torch.float64])
def test_rejects_unsupported_input_dtypes(bad_dtype):
    q, k, w, topk_idxs = predict_inputs()
    k = torch.zeros_like(k, dtype=bad_dtype)
    with pytest.raises(RuntimeError, match="does not support"):
        binding.sparse_indexer_predict(q=q, k=k, w=w, topk_idxs=topk_idxs)


@pytest.mark.parametrize("call_layer", [False, True])
def test_rejects_cpu_tensors(call_layer):
    q, k, w, topk_idxs = predict_inputs()
    q, k, w, topk_idxs = q.cpu(), k.cpu(), w.cpu(), topk_idxs.cpu()
    with pytest.raises(ValueError, match="cuda device"):
        if call_layer:
            layer.sparse_indexer_score_recompute_wrapper(q, k, w, topk_idxs)
        else:
            binding.sparse_indexer_predict(q=q, k=k, w=w, topk_idxs=topk_idxs)


def test_binding_rejects_non_contiguous_tensors():
    q, k, w, topk_idxs = predict_inputs()
    with pytest.raises(ValueError, match="non-contiguous"):
        binding.sparse_indexer_predict(q=q.transpose(1, 2), k=k, w=w, topk_idxs=topk_idxs)


def test_runs_on_a_non_default_stream():
    q, k, w, topk_idxs = predict_inputs()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        result = layer.sparse_indexer_score_recompute_wrapper(q, k, w, topk_idxs, sm_scale=1.0)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    assert result["predict"].shape == (2, 8, 6)
    assert result["predict"].dtype == torch.float32
