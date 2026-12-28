# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""API behaviour of the selected-keys indexer backward, ``indexer_bwd_sparse``.

Covers the layer's ``indexer_backward_wrapper`` and the binding's ``indexer_bwd_sparse``:
documented outputs and dtypes, the in-place overwrite of ``attn_score``, the device
``grad_loss`` scalar, global row-id selections, and the rejected inputs.
"""

import pytest
import torch

import flash_train.flash_train_torch.dsa as dsa_binding
import flash_train.pytorch.dsa as dsa_layer

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="no visible HCU device")


def _rand(*shape, dtype=torch.float32, seed=0):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(*shape, device="cuda", generator=generator).to(dtype)


def _inputs(batch=2, seq_q=8, seq_k=16, heads=4, head_dim=32, topk=6, dtype=torch.bfloat16, seed=17):
    index_q = _rand(batch, seq_q, heads, head_dim, dtype=dtype, seed=seed)
    weights = _rand(batch, seq_q, heads, dtype=dtype, seed=seed + 1)
    index_k = _rand(batch, seq_k, head_dim, dtype=dtype, seed=seed + 2)
    generator = torch.Generator(device="cuda").manual_seed(seed + 3)
    topk_idxs = torch.randint(0, seq_k, (batch, seq_q, topk), device="cuda", generator=generator, dtype=torch.int32)
    attn_score = _rand(batch, seq_q, topk, seed=seed + 4)
    index_score = _rand(batch, seq_q, topk, seed=seed + 5)
    grad_loss = torch.ones((), device="cuda", dtype=torch.float32)
    return index_q, weights, index_k, attn_score, index_score, topk_idxs, grad_loss


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_layer_returns_the_three_indexer_gradients(dtype):
    index_q, weights, index_k, attn_score, index_score, topk_idxs, grad_loss = _inputs(dtype=dtype)
    result = dsa_layer.indexer_backward_wrapper(
        index_q,
        weights,
        index_k,
        attn_score,
        index_score,
        topk_idxs,
        grad_loss=grad_loss,
    )
    assert set(result) == {"d_index_q", "d_weights", "d_index_k"}
    assert result["d_index_q"].shape == index_q.shape and result["d_index_q"].dtype == dtype
    assert result["d_weights"].shape == weights.shape and result["d_weights"].dtype == dtype
    assert result["d_index_k"].shape == index_k.shape and result["d_index_k"].dtype == dtype


def test_layer_overwrites_attn_score_in_place():
    index_q, weights, index_k, attn_score, index_score, topk_idxs, grad_loss = _inputs()
    before = attn_score.clone()
    dsa_layer.indexer_backward_wrapper(
        index_q, weights, index_k, attn_score, index_score, topk_idxs, grad_loss=grad_loss
    )
    assert not torch.equal(attn_score, before)


def test_layer_leaves_a_non_contiguous_attn_score_rejected():
    """The wrapper keeps ``attn_score`` in place, so it must arrive contiguous."""
    index_q, weights, index_k, attn_score, index_score, topk_idxs, grad_loss = _inputs()
    buffer = _rand(2, 6, 8, seed=51)
    attn_score_view = buffer.permute(0, 2, 1)[:, :, :6]
    attn_score_view.copy_(attn_score)
    assert not attn_score_view.is_contiguous()
    with pytest.raises(ValueError, match="non-contiguous"):
        dsa_layer.indexer_backward_wrapper(
            index_q, weights, index_k, attn_score_view, index_score, topk_idxs, grad_loss=grad_loss
        )


@pytest.mark.parametrize("topk_indices_global", [False, True])
def test_layer_accepts_both_selection_conventions(topk_indices_global):
    index_q, weights, index_k, attn_score, index_score, topk_idxs, grad_loss = _inputs()
    if topk_indices_global:
        topk_idxs = topk_idxs + index_k.shape[1]
    result = dsa_layer.indexer_backward_wrapper(
        index_q,
        weights,
        index_k,
        attn_score,
        index_score,
        topk_idxs,
        sm_scale=0.5,
        loss_coeff=2.0,
        topk_indices_global=topk_indices_global,
        block_I=64,
        grad_loss=grad_loss,
    )
    assert result["d_index_q"].shape == index_q.shape


def test_layer_accepts_a_bf16_grad_loss_scalar():
    index_q, weights, index_k, attn_score, index_score, topk_idxs, _ = _inputs()
    grad_loss = torch.ones((), device="cuda", dtype=torch.bfloat16)
    result = dsa_layer.indexer_backward_wrapper(
        index_q, weights, index_k, attn_score, index_score, topk_idxs, grad_loss=grad_loss
    )
    assert result["d_index_k"].shape == index_k.shape


def test_layer_mixed_storage_dtypes_keep_their_own_gradient_dtype():
    index_q, weights, index_k, attn_score, index_score, topk_idxs, grad_loss = _inputs()
    index_q = index_q.to(torch.float32)
    weights = weights.to(torch.bfloat16)
    index_k = index_k.to(torch.float16)
    result = dsa_layer.indexer_backward_wrapper(
        index_q, weights, index_k, attn_score, index_score, topk_idxs, grad_loss=grad_loss
    )
    assert result["d_index_q"].dtype == torch.float32
    assert result["d_weights"].dtype == torch.bfloat16
    assert result["d_index_k"].dtype == torch.float16


def test_layer_runs_on_a_non_default_stream():
    index_q, weights, index_k, attn_score, index_score, topk_idxs, grad_loss = _inputs()
    expected = dsa_layer.indexer_backward_wrapper(
        index_q, weights, index_k, attn_score.clone(), index_score, topk_idxs, grad_loss=grad_loss
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        actual = dsa_layer.indexer_backward_wrapper(
            index_q, weights, index_k, attn_score.clone(), index_score, topk_idxs, grad_loss=grad_loss
        )
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    for name in ("d_index_q", "d_weights", "d_index_k"):
        torch.testing.assert_close(actual[name], expected[name], rtol=2e-2, atol=2e-2)


def test_binding_returns_the_overwritten_score_before_the_gradients():
    index_q, weights, index_k, attn_score, index_score, topk_idxs, grad_loss = _inputs()
    result = dsa_binding.indexer_bwd_sparse(
        index_q=index_q,
        weights=weights,
        index_k=index_k,
        attn_score=attn_score,
        index_score=index_score,
        topk_idxs=topk_idxs,
        grad_loss=grad_loss,
    )
    assert len(result) == 4
    assert result[0].data_ptr() == attn_score.data_ptr()
    assert result[0].shape == attn_score.shape and result[0].dtype == torch.float32
    assert result[1].shape == index_q.shape and result[1].dtype == index_q.dtype
    assert result[2].shape == weights.shape and result[2].dtype == weights.dtype
    assert result[3].shape == index_k.shape and result[3].dtype == index_k.dtype


def test_binding_rejects_a_cpu_tensor():
    index_q, weights, index_k, attn_score, index_score, topk_idxs, grad_loss = _inputs()
    index_k = index_k.cpu()
    with pytest.raises(ValueError, match="indexer_bwd_sparse: index_k must be a tensor on a cuda device"):
        dsa_binding.indexer_bwd_sparse(
            index_q=index_q,
            weights=weights,
            index_k=index_k,
            attn_score=attn_score,
            index_score=index_score,
            topk_idxs=topk_idxs,
            grad_loss=grad_loss,
        )


def test_binding_rejects_an_int64_selection():
    index_q, weights, index_k, attn_score, index_score, topk_idxs, grad_loss = _inputs()
    with pytest.raises(RuntimeError, match="topk_indices must be INT32"):
        dsa_binding.indexer_bwd_sparse(
            index_q=index_q,
            weights=weights,
            index_k=index_k,
            attn_score=attn_score,
            index_score=index_score,
            topk_idxs=topk_idxs.to(torch.int64),
            grad_loss=grad_loss,
        )


def test_binding_rejects_a_zero_selection_width():
    index_q, weights, index_k, attn_score, index_score, _, grad_loss = _inputs()
    empty = _rand(2, 8, 0, seed=57)
    with pytest.raises(RuntimeError, match="dimension 2 of topk_indices must be positive"):
        dsa_binding.indexer_bwd_sparse(
            index_q=index_q,
            weights=weights,
            index_k=index_k,
            attn_score=empty,
            index_score=empty.clone(),
            topk_idxs=torch.zeros(2, 8, 0, device="cuda", dtype=torch.int32),
            grad_loss=grad_loss,
        )


def test_binding_rejects_a_wrong_rank_selection():
    index_q, weights, index_k, attn_score, index_score, topk_idxs, grad_loss = _inputs()
    with pytest.raises(RuntimeError, match="topk_indices must be"):
        dsa_binding.indexer_bwd_sparse(
            index_q=index_q,
            weights=weights,
            index_k=index_k,
            attn_score=attn_score,
            index_score=index_score,
            topk_idxs=topk_idxs[0],
            grad_loss=grad_loss,
        )


@pytest.mark.parametrize("dtype", [torch.int32, torch.float64])
def test_binding_rejects_unsupported_storage_dtypes(dtype):
    index_q, weights, index_k, attn_score, index_score, topk_idxs, grad_loss = _inputs()
    with pytest.raises(RuntimeError, match="does not support problem"):
        dsa_binding.indexer_bwd_sparse(
            index_q=index_q.to(dtype),
            weights=weights,
            index_k=index_k,
            attn_score=attn_score,
            index_score=index_score,
            topk_idxs=topk_idxs,
            grad_loss=grad_loss,
        )


def test_binding_rejects_an_fp16_index_score():
    index_q, weights, index_k, attn_score, index_score, topk_idxs, grad_loss = _inputs()
    with pytest.raises(RuntimeError, match="index_score must be FP32"):
        dsa_binding.indexer_bwd_sparse(
            index_q=index_q,
            weights=weights,
            index_k=index_k,
            attn_score=attn_score,
            index_score=index_score.to(torch.float16),
            topk_idxs=topk_idxs,
            grad_loss=grad_loss,
        )


def test_binding_rejects_an_attn_score_off_index_score():
    index_q, weights, index_k, attn_score, index_score, topk_idxs, grad_loss = _inputs()
    narrow = _rand(2, 8, 4, seed=61)
    with pytest.raises(RuntimeError, match="attn_score must have index_score's shape"):
        dsa_binding.indexer_bwd_sparse(
            index_q=index_q,
            weights=weights,
            index_k=index_k,
            attn_score=narrow,
            index_score=index_score,
            topk_idxs=topk_idxs,
            grad_loss=grad_loss,
        )


def test_binding_rejects_a_rank_one_grad_loss():
    index_q, weights, index_k, attn_score, index_score, topk_idxs, _ = _inputs()
    grad_loss = torch.ones(1, device="cuda", dtype=torch.float32)
    with pytest.raises(RuntimeError, match="grad_loss must be a scalar of rank zero"):
        dsa_binding.indexer_bwd_sparse(
            index_q=index_q,
            weights=weights,
            index_k=index_k,
            attn_score=attn_score,
            index_score=index_score,
            topk_idxs=topk_idxs,
            grad_loss=grad_loss,
        )


def test_binding_rejects_a_non_finite_sm_scale():
    index_q, weights, index_k, attn_score, index_score, topk_idxs, grad_loss = _inputs()
    with pytest.raises(RuntimeError, match="sm_scale must be finite"):
        dsa_binding.indexer_bwd_sparse(
            index_q=index_q,
            weights=weights,
            index_k=index_k,
            attn_score=attn_score,
            index_score=index_score,
            topk_idxs=topk_idxs,
            sm_scale=float("inf"),
            grad_loss=grad_loss,
        )


def test_binding_does_not_read_grad_loss_back_to_the_host():
    """The documented contract runs the loss scalar on the device: no host readback."""
    index_q, weights, index_k, attn_score, index_score, topk_idxs, grad_loss = _inputs()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
        dsa_binding.indexer_bwd_sparse(
            index_q=index_q,
            weights=weights,
            index_k=index_k,
            attn_score=attn_score,
            index_score=index_score,
            topk_idxs=topk_idxs,
            grad_loss=grad_loss,
        )
    assert not any(event.key == "aten::item" for event in profile.key_averages())
