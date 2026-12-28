# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""API behaviour of the packed-batch indexer backward, ``indexer_bwd_dense_thd``.

Covers the layer's ``dense_indexer_backward_wrapper`` THD path (including the ``cu_seqlens_kv``
aliases and ``q_causal_offsets``) and the binding's ``indexer_bwd_dense_thd``: documented outputs,
the in-place overwrite of ``index_score``, and the rejected inputs around the ``cu_seqlens``
conventions.
"""

import pytest
import torch

import flash_train.flash_train_torch.dsa as dsa_binding
import flash_train.pytorch.dsa as dsa_layer

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="no visible HCU device")


def _rand(*shape, dtype=torch.float32, seed=0):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(*shape, device="cuda", generator=generator).to(dtype)


def _inputs(rows=8, heads=4, head_dim=32, width=4, dtype=torch.bfloat16, seed=23):
    """One packed batch of two sequences of four queries over four keys."""
    index_q = _rand(rows, heads, head_dim, dtype=dtype, seed=seed)
    weights = _rand(rows, heads, dtype=dtype, seed=seed + 1)
    index_k = _rand(width, head_dim, dtype=dtype, seed=seed + 2)
    attn_score = _rand(rows, width, seed=seed + 3)
    attn_l1norm = _rand(rows, seed=seed + 4)
    index_score = _rand(rows, width, seed=seed + 5)
    index_lse = _rand(rows, seed=seed + 6)
    grad_loss = torch.ones((), device="cuda", dtype=torch.float32)
    cu = torch.tensor([0, 4, 8], device="cuda", dtype=torch.int32)
    return index_q, weights, index_k, attn_score, attn_l1norm, index_score, index_lse, grad_loss, cu


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_layer_returns_the_three_indexer_gradients_in_thd_mode(dtype):
    index_q, weights, index_k, attn_score, attn_l1norm, index_score, index_lse, grad_loss, cu = _inputs(dtype=dtype)
    result = dsa_layer.dense_indexer_backward_wrapper(
        index_q,
        weights,
        index_k,
        attn_score,
        attn_l1norm,
        index_score,
        index_lse,
        cu_seqlens_q=cu,
        cu_seqlens_k=cu,
        grad_loss=grad_loss,
    )
    assert set(result) == {"d_index_q", "d_weights", "d_index_k"}
    assert result["d_index_q"].shape == index_q.shape and result["d_index_q"].dtype == dtype
    assert result["d_weights"].shape == weights.shape and result["d_weights"].dtype == dtype
    assert result["d_index_k"].shape == index_k.shape and result["d_index_k"].dtype == dtype


def test_layer_accepts_the_cu_seqlens_kv_aliases():
    index_q, weights, index_k, attn_score, attn_l1norm, index_score, index_lse, grad_loss, cu = _inputs()
    by_k = dsa_layer.dense_indexer_backward_wrapper(
        index_q,
        weights,
        index_k,
        attn_score,
        attn_l1norm,
        index_score.clone(),
        index_lse,
        cu_seqlens_q=cu,
        cu_seqlens_k=cu,
        grad_loss=grad_loss,
    )
    by_kv = dsa_layer.dense_indexer_backward_wrapper(
        index_q,
        weights,
        index_k,
        attn_score,
        attn_l1norm,
        index_score.clone(),
        index_lse,
        cu_seqlens_q=cu,
        cu_seqlens_kv=cu,
        grad_loss=grad_loss,
    )
    with_alias = dsa_layer.dense_indexer_backward_wrapper(
        index_q,
        weights,
        index_k,
        attn_score,
        attn_l1norm,
        index_score.clone(),
        index_lse,
        cu_seqlens_q=cu,
        cu_seqlens_k=cu,
        max_seqlen_q=4,
        max_seqlen_k=4,
        max_seqlen_kv=4,
        grad_loss=grad_loss,
    )
    for name in ("d_index_q", "d_weights", "d_index_k"):
        torch.testing.assert_close(by_kv[name], by_k[name], rtol=2e-2, atol=2e-2)
        torch.testing.assert_close(with_alias[name], by_k[name], rtol=2e-2, atol=2e-2)


def test_layer_accepts_q_causal_offsets():
    index_q, weights, index_k, attn_score, attn_l1norm, index_score, index_lse, grad_loss, cu = _inputs()
    offsets = torch.zeros(2, device="cuda", dtype=torch.int32)
    result = dsa_layer.dense_indexer_backward_wrapper(
        index_q,
        weights,
        index_k,
        attn_score,
        attn_l1norm,
        index_score,
        index_lse,
        cu_seqlens_q=cu,
        cu_seqlens_k=cu,
        q_causal_offsets=offsets,
        grad_loss=grad_loss,
    )
    assert result["d_index_q"].shape == index_q.shape


def test_layer_overwrites_index_score_in_place():
    index_q, weights, index_k, attn_score, attn_l1norm, index_score, index_lse, grad_loss, cu = _inputs()
    before = index_score.clone()
    dsa_layer.dense_indexer_backward_wrapper(
        index_q,
        weights,
        index_k,
        attn_score,
        attn_l1norm,
        index_score,
        index_lse,
        cu_seqlens_q=cu,
        cu_seqlens_k=cu,
        grad_loss=grad_loss,
    )
    assert not torch.equal(index_score, before)


def test_layer_mixed_storage_dtypes_run_in_thd_mode():
    index_q, weights, index_k, attn_score, attn_l1norm, index_score, index_lse, grad_loss, cu = _inputs()
    index_q = index_q.to(torch.bfloat16)
    index_k = index_k.to(torch.float32)
    weights = weights.to(torch.float16)
    result = dsa_layer.dense_indexer_backward_wrapper(
        index_q,
        weights,
        index_k,
        attn_score,
        attn_l1norm,
        index_score,
        index_lse,
        cu_seqlens_q=cu,
        cu_seqlens_k=cu,
        grad_loss=grad_loss,
    )
    assert result["d_index_q"].dtype == torch.bfloat16
    assert result["d_weights"].dtype == torch.float16
    assert result["d_index_k"].dtype == torch.float32


def test_layer_runs_on_a_non_default_stream():
    index_q, weights, index_k, attn_score, attn_l1norm, index_score, index_lse, grad_loss, cu = _inputs()
    expected = dsa_layer.dense_indexer_backward_wrapper(
        index_q,
        weights,
        index_k,
        attn_score,
        attn_l1norm,
        index_score.clone(),
        index_lse,
        cu_seqlens_q=cu,
        cu_seqlens_k=cu,
        grad_loss=grad_loss,
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        actual = dsa_layer.dense_indexer_backward_wrapper(
            index_q,
            weights,
            index_k,
            attn_score,
            attn_l1norm,
            index_score.clone(),
            index_lse,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            grad_loss=grad_loss,
        )
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    for name in ("d_index_q", "d_weights", "d_index_k"):
        torch.testing.assert_close(actual[name], expected[name], rtol=2e-2, atol=2e-2)


def test_binding_returns_the_overwritten_score_before_the_gradients():
    index_q, weights, index_k, attn_score, attn_l1norm, index_score, index_lse, grad_loss, cu = _inputs()
    result = dsa_binding.indexer_bwd_dense_thd(
        index_q=index_q,
        weights=weights,
        index_k=index_k,
        attn_score=attn_score,
        attn_l1norm=attn_l1norm,
        index_score=index_score,
        index_lse=index_lse,
        cu_seqlens_q=cu,
        cu_seqlens_k=cu,
        grad_loss=grad_loss,
    )
    assert len(result) == 4
    assert result[0].data_ptr() == index_score.data_ptr()
    assert result[0].shape == index_score.shape and result[0].dtype == torch.float32
    assert result[1].shape == index_q.shape and result[1].dtype == index_q.dtype
    assert result[2].shape == weights.shape and result[2].dtype == weights.dtype
    assert result[3].shape == index_k.shape and result[3].dtype == index_k.dtype


def test_binding_accepts_a_zero_q_causal_offsets():
    index_q, weights, index_k, attn_score, attn_l1norm, index_score, index_lse, grad_loss, cu = _inputs()
    offsets = torch.zeros(2, device="cuda", dtype=torch.int32)
    result = dsa_binding.indexer_bwd_dense_thd(
        index_q=index_q,
        weights=weights,
        index_k=index_k,
        attn_score=attn_score,
        attn_l1norm=attn_l1norm,
        index_score=index_score,
        index_lse=index_lse,
        cu_seqlens_q=cu,
        cu_seqlens_k=cu,
        q_causal_offsets=offsets,
        grad_loss=grad_loss,
    )
    assert result[1].shape == index_q.shape


def test_binding_rejects_an_int64_cu_seqlens():
    index_q, weights, index_k, attn_score, attn_l1norm, index_score, index_lse, grad_loss, cu = _inputs()
    with pytest.raises(RuntimeError, match="cu_seqlens_q must be INT32"):
        dsa_binding.indexer_bwd_dense_thd(
            index_q=index_q,
            weights=weights,
            index_k=index_k,
            attn_score=attn_score,
            attn_l1norm=attn_l1norm,
            index_score=index_score,
            index_lse=index_lse,
            cu_seqlens_q=cu.to(torch.int64),
            cu_seqlens_k=cu,
            grad_loss=grad_loss,
        )


def test_binding_rejects_a_wrong_rank_cu_seqlens():
    index_q, weights, index_k, attn_score, attn_l1norm, index_score, index_lse, grad_loss, cu = _inputs()
    with pytest.raises(RuntimeError, match="cu_seqlens_k must be"):
        dsa_binding.indexer_bwd_dense_thd(
            index_q=index_q,
            weights=weights,
            index_k=index_k,
            attn_score=attn_score,
            attn_l1norm=attn_l1norm,
            index_score=index_score,
            index_lse=index_lse,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu.unsqueeze(0),
            grad_loss=grad_loss,
        )


def test_binding_rejects_a_cpu_cu_seqlens():
    index_q, weights, index_k, attn_score, attn_l1norm, index_score, index_lse, grad_loss, cu = _inputs()
    with pytest.raises(ValueError, match="cu_seqlens_q must be a tensor on a cuda device"):
        dsa_binding.indexer_bwd_dense_thd(
            index_q=index_q,
            weights=weights,
            index_k=index_k,
            attn_score=attn_score,
            attn_l1norm=attn_l1norm,
            index_score=index_score,
            index_lse=index_lse,
            cu_seqlens_q=cu.cpu(),
            cu_seqlens_k=cu,
            grad_loss=grad_loss,
        )


def test_binding_rejects_a_q_causal_offsets_off_the_sequence_count():
    index_q, weights, index_k, attn_score, attn_l1norm, index_score, index_lse, grad_loss, cu = _inputs()
    offsets = torch.zeros(3, device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="q_causal_offsets"):
        dsa_binding.indexer_bwd_dense_thd(
            index_q=index_q,
            weights=weights,
            index_k=index_k,
            attn_score=attn_score,
            attn_l1norm=attn_l1norm,
            index_score=index_score,
            index_lse=index_lse,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            q_causal_offsets=offsets,
            grad_loss=grad_loss,
        )


def test_binding_rejects_an_int64_q_causal_offsets():
    index_q, weights, index_k, attn_score, attn_l1norm, index_score, index_lse, grad_loss, cu = _inputs()
    offsets = torch.zeros(2, device="cuda", dtype=torch.int64)
    with pytest.raises(RuntimeError, match="q_causal_offsets must be INT32"):
        dsa_binding.indexer_bwd_dense_thd(
            index_q=index_q,
            weights=weights,
            index_k=index_k,
            attn_score=attn_score,
            attn_l1norm=attn_l1norm,
            index_score=index_score,
            index_lse=index_lse,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            q_causal_offsets=offsets,
            grad_loss=grad_loss,
        )


def test_binding_rejects_an_index_score_width_off_attn_score():
    index_q, weights, index_k, attn_score, attn_l1norm, index_score, index_lse, grad_loss, cu = _inputs()
    narrow = _rand(8, 2, seed=43)
    with pytest.raises(RuntimeError, match="attn_score must have index_score's shape"):
        dsa_binding.indexer_bwd_dense_thd(
            index_q=index_q,
            weights=weights,
            index_k=index_k,
            attn_score=attn_score,
            attn_l1norm=attn_l1norm,
            index_score=narrow,
            index_lse=index_lse,
            cu_seqlens_q=cu,
            cu_seqlens_k=cu,
            grad_loss=grad_loss,
        )


def test_binding_rejects_a_single_entry_cu_seqlens():
    index_q, weights, index_k, attn_score, attn_l1norm, index_score, index_lse, grad_loss, cu = _inputs()
    empty = torch.zeros(1, device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="cu_seqlens_q must hold at least two entries"):
        dsa_binding.indexer_bwd_dense_thd(
            index_q=index_q,
            weights=weights,
            index_k=index_k,
            attn_score=attn_score,
            attn_l1norm=attn_l1norm,
            index_score=index_score,
            index_lse=index_lse,
            cu_seqlens_q=empty,
            cu_seqlens_k=empty,
            grad_loss=grad_loss,
        )
