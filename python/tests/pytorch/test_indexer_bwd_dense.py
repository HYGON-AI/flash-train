# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""API behaviour of the uncompressed-key indexer backward, ``indexer_bwd_dense``.

Covers the layer's ``dense_indexer_backward_wrapper`` batch path and the binding's
``indexer_bwd_dense``: documented outputs and their dtypes, the in-place overwrite of
``index_score``, mixed storage dtypes, and the rejected inputs.
"""

import pytest
import torch

import flash_train.flash_train_torch.dsa as dsa_binding
import flash_train.pytorch.dsa as dsa_layer

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="no visible HCU device")


def _rand(*shape, dtype=torch.float32, seed=0):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(*shape, device="cuda", generator=generator).to(dtype)


def _inputs(batch=2, seq_q=8, seq_k=16, heads=4, head_dim=32, dtype=torch.bfloat16, seed=17):
    index_q = _rand(batch, seq_q, heads, head_dim, dtype=dtype, seed=seed)
    weights = _rand(batch, seq_q, heads, dtype=dtype, seed=seed + 1)
    index_k = _rand(batch, seq_k, head_dim, dtype=dtype, seed=seed + 2)
    attn_score = _rand(batch, seq_q, seq_k, seed=seed + 3)
    attn_l1norm = _rand(batch, seq_q, seed=seed + 4)
    index_score = _rand(batch, seq_q, seq_k, seed=seed + 5)
    index_lse = _rand(batch, seq_q, seed=seed + 6)
    grad_loss = torch.ones((), device="cuda", dtype=torch.float32)
    return index_q, weights, index_k, attn_score, attn_l1norm, index_score, index_lse, grad_loss


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_layer_returns_the_three_indexer_gradients(dtype):
    index_q, weights, index_k, attn_score, attn_l1norm, index_score, index_lse, grad_loss = _inputs(dtype=dtype)
    result = dsa_layer.dense_indexer_backward_wrapper(
        index_q,
        weights,
        index_k,
        attn_score,
        attn_l1norm,
        index_score,
        index_lse,
        grad_loss=grad_loss,
    )
    assert set(result) == {"d_index_q", "d_weights", "d_index_k"}
    assert result["d_index_q"].shape == index_q.shape
    assert result["d_weights"].shape == weights.shape
    assert result["d_index_k"].shape == index_k.shape
    assert result["d_index_q"].dtype == index_q.dtype
    assert result["d_weights"].dtype == weights.dtype
    assert result["d_index_k"].dtype == index_k.dtype
    for value in result.values():
        assert value.is_cuda


def test_layer_default_scalars_and_explicit_ones_both_run():
    tensors = _inputs()
    default = dsa_layer.dense_indexer_backward_wrapper(*tensors[:7], grad_loss=tensors[7])
    explicit = dsa_layer.dense_indexer_backward_wrapper(
        *tensors[:7], sm_scale=0.5, loss_coeff=2.0, ratio=4, grad_loss=tensors[7]
    )
    assert set(default) == set(explicit) == {"d_index_q", "d_weights", "d_index_k"}


def test_layer_overwrites_a_contiguous_index_score_in_place():
    index_q, weights, index_k, attn_score, attn_l1norm, index_score, index_lse, grad_loss = _inputs()
    before = index_score.clone()
    dsa_layer.dense_indexer_backward_wrapper(
        index_q, weights, index_k, attn_score, attn_l1norm, index_score, index_lse, grad_loss=grad_loss
    )
    assert not torch.equal(index_score, before)


def test_layer_mixed_storage_dtypes_keep_their_own_gradient_dtype():
    index_q, weights, index_k, attn_score, attn_l1norm, index_score, index_lse, grad_loss = _inputs(
        dtype=torch.bfloat16
    )
    index_k = index_k.to(torch.float32)
    weights = weights.to(torch.float16)
    result = dsa_layer.dense_indexer_backward_wrapper(
        index_q, weights, index_k, attn_score, attn_l1norm, index_score, index_lse, grad_loss=grad_loss
    )
    assert result["d_index_q"].dtype == torch.bfloat16
    assert result["d_weights"].dtype == torch.float16
    assert result["d_index_k"].dtype == torch.float32


def test_layer_accepts_a_bf16_grad_loss_scalar():
    index_q, weights, index_k, attn_score, attn_l1norm, index_score, index_lse, _ = _inputs()
    grad_loss = torch.ones((), device="cuda", dtype=torch.bfloat16)
    result = dsa_layer.dense_indexer_backward_wrapper(
        index_q, weights, index_k, attn_score, attn_l1norm, index_score, index_lse, grad_loss=grad_loss
    )
    assert result["d_index_q"].shape == index_q.shape


def test_layer_non_contiguous_inputs_are_made_contiguous():
    index_q, weights, index_k, attn_score, attn_l1norm, index_score, index_lse, grad_loss = _inputs()
    scattered = torch.empty(2, 4, 16, 64, device="cuda", dtype=torch.bfloat16)
    index_q_view = scattered.permute(0, 2, 1, 3)[:, :8, :, :32]
    index_q_view.copy_(index_q)
    assert not index_q_view.is_contiguous()
    expected = dsa_layer.dense_indexer_backward_wrapper(
        index_q, weights, index_k, attn_score, attn_l1norm, index_score.clone(), index_lse, grad_loss=grad_loss
    )
    actual = dsa_layer.dense_indexer_backward_wrapper(
        index_q_view,
        weights,
        index_k,
        attn_score,
        attn_l1norm,
        index_score.clone(),
        index_lse,
        grad_loss=grad_loss,
    )
    for name in ("d_index_q", "d_weights", "d_index_k"):
        torch.testing.assert_close(actual[name], expected[name], rtol=2e-2, atol=2e-2)


def test_layer_runs_on_a_non_default_stream():
    index_q, weights, index_k, attn_score, attn_l1norm, index_score, index_lse, grad_loss = _inputs()
    expected = dsa_layer.dense_indexer_backward_wrapper(
        index_q, weights, index_k, attn_score, attn_l1norm, index_score.clone(), index_lse, grad_loss=grad_loss
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        actual = dsa_layer.dense_indexer_backward_wrapper(
            index_q, weights, index_k, attn_score, attn_l1norm, index_score.clone(), index_lse, grad_loss=grad_loss
        )
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    for name in ("d_index_q", "d_weights", "d_index_k"):
        torch.testing.assert_close(actual[name], expected[name], rtol=2e-2, atol=2e-2)


def test_binding_returns_the_overwritten_score_before_the_gradients():
    index_q, weights, index_k, attn_score, attn_l1norm, index_score, index_lse, grad_loss = _inputs()
    result = dsa_binding.indexer_bwd_dense(
        index_q=index_q,
        weights=weights,
        index_k=index_k,
        attn_score=attn_score,
        attn_l1norm=attn_l1norm,
        index_score=index_score,
        index_lse=index_lse,
        grad_loss=grad_loss,
    )
    assert len(result) == 4
    assert result[0].data_ptr() == index_score.data_ptr()
    assert result[0].shape == index_score.shape
    assert result[1].shape == index_q.shape and result[1].dtype == index_q.dtype
    assert result[2].shape == weights.shape and result[2].dtype == weights.dtype
    assert result[3].shape == index_k.shape and result[3].dtype == index_k.dtype


def test_binding_rejects_a_cpu_tensor():
    index_q, weights, index_k, attn_score, attn_l1norm, index_score, index_lse, grad_loss = _inputs()
    index_q = index_q.cpu()
    with pytest.raises(ValueError, match="indexer_bwd_dense: index_q must be a tensor on a cuda device"):
        dsa_binding.indexer_bwd_dense(
            index_q=index_q,
            weights=weights,
            index_k=index_k,
            attn_score=attn_score,
            attn_l1norm=attn_l1norm,
            index_score=index_score,
            index_lse=index_lse,
            grad_loss=grad_loss,
        )


def test_binding_rejects_a_non_contiguous_tensor():
    index_q, weights, index_k, attn_score, attn_l1norm, index_score, index_lse, grad_loss = _inputs()
    index_q = torch.empty(2, 8, 4, 64, device="cuda", dtype=torch.bfloat16)[:, :, :, :32]
    index_q.copy_(_rand(2, 8, 4, 32, dtype=torch.bfloat16, seed=5))
    assert not index_q.is_contiguous()
    with pytest.raises(ValueError, match="non-contiguous"):
        dsa_binding.indexer_bwd_dense(
            index_q=index_q,
            weights=weights,
            index_k=index_k,
            attn_score=attn_score,
            attn_l1norm=attn_l1norm,
            index_score=index_score,
            index_lse=index_lse,
            grad_loss=grad_loss,
        )


def test_binding_rejects_a_wrong_rank():
    index_q, weights, index_k, attn_score, attn_l1norm, index_score, index_lse, grad_loss = _inputs()
    packed_q, packed_w = index_q[0], weights[0]
    with pytest.raises(RuntimeError, match="index_q must be"):
        dsa_binding.indexer_bwd_dense(
            index_q=packed_q,
            weights=packed_w,
            index_k=index_k,
            attn_score=attn_score,
            attn_l1norm=attn_l1norm,
            index_score=index_score,
            index_lse=index_lse,
            grad_loss=grad_loss,
        )


@pytest.mark.parametrize("dtype", [torch.int32, torch.float64])
def test_binding_rejects_unsupported_storage_dtypes(dtype):
    index_q, weights, index_k, attn_score, attn_l1norm, index_score, index_lse, grad_loss = _inputs()
    with pytest.raises(RuntimeError, match="does not support problem"):
        dsa_binding.indexer_bwd_dense(
            index_q=index_q.to(dtype),
            weights=weights,
            index_k=index_k,
            attn_score=attn_score,
            attn_l1norm=attn_l1norm,
            index_score=index_score,
            index_lse=index_lse,
            grad_loss=grad_loss,
        )


def test_binding_rejects_an_fp16_attn_score():
    index_q, weights, index_k, attn_score, attn_l1norm, index_score, index_lse, grad_loss = _inputs()
    with pytest.raises(RuntimeError, match="attn_score must be FP32"):
        dsa_binding.indexer_bwd_dense(
            index_q=index_q,
            weights=weights,
            index_k=index_k,
            attn_score=attn_score.to(torch.float16),
            attn_l1norm=attn_l1norm,
            index_score=index_score,
            index_lse=index_lse,
            grad_loss=grad_loss,
        )


def test_binding_rejects_a_weights_shape_off_index_q():
    index_q, weights, index_k, attn_score, attn_l1norm, index_score, index_lse, grad_loss = _inputs()
    weights = _rand(2, 8, 3, dtype=weights.dtype, seed=23)
    with pytest.raises(RuntimeError, match="dimension 2 of weights must equal dimension 2 of index_q"):
        dsa_binding.indexer_bwd_dense(
            index_q=index_q,
            weights=weights,
            index_k=index_k,
            attn_score=attn_score,
            attn_l1norm=attn_l1norm,
            index_score=index_score,
            index_lse=index_lse,
            grad_loss=grad_loss,
        )


def test_binding_rejects_an_index_k_head_dim_off_index_q():
    index_q, weights, index_k, attn_score, attn_l1norm, index_score, index_lse, grad_loss = _inputs()
    index_k = _rand(index_k.shape[0], index_k.shape[1], index_k.shape[2] + 8, dtype=index_k.dtype, seed=99)
    with pytest.raises(RuntimeError, match="dimension 2 of index_k must equal dimension 3 of index_q"):
        dsa_binding.indexer_bwd_dense(
            index_q=index_q,
            weights=weights,
            index_k=index_k,
            attn_score=attn_score,
            attn_l1norm=attn_l1norm,
            index_score=index_score,
            index_lse=index_lse,
            grad_loss=grad_loss,
        )


def test_binding_rejects_a_zero_ratio():
    index_q, weights, index_k, attn_score, attn_l1norm, index_score, index_lse, grad_loss = _inputs()
    with pytest.raises(RuntimeError, match="ratio must be positive"):
        dsa_binding.indexer_bwd_dense(
            index_q=index_q,
            weights=weights,
            index_k=index_k,
            attn_score=attn_score,
            attn_l1norm=attn_l1norm,
            index_score=index_score,
            index_lse=index_lse,
            ratio=0,
            grad_loss=grad_loss,
        )


@pytest.mark.parametrize(
    "name,kwargs",
    [("sm_scale", {"sm_scale": float("inf")}), ("loss_coeff", {"loss_coeff": float("nan")})],
)
def test_binding_rejects_a_non_finite_scalar(name, kwargs):
    index_q, weights, index_k, attn_score, attn_l1norm, index_score, index_lse, grad_loss = _inputs()
    with pytest.raises(RuntimeError, match=f"{name} must be finite"):
        dsa_binding.indexer_bwd_dense(
            index_q=index_q,
            weights=weights,
            index_k=index_k,
            attn_score=attn_score,
            attn_l1norm=attn_l1norm,
            index_score=index_score,
            index_lse=index_lse,
            grad_loss=grad_loss,
            **kwargs,
        )


def test_binding_rejects_a_rank_one_grad_loss():
    index_q, weights, index_k, attn_score, attn_l1norm, index_score, index_lse, _ = _inputs()
    grad_loss = torch.ones(1, device="cuda", dtype=torch.float32)
    with pytest.raises(RuntimeError, match="grad_loss must be a scalar of rank zero"):
        dsa_binding.indexer_bwd_dense(
            index_q=index_q,
            weights=weights,
            index_k=index_k,
            attn_score=attn_score,
            attn_l1norm=attn_l1norm,
            index_score=index_score,
            index_lse=index_lse,
            grad_loss=grad_loss,
        )


def test_binding_rejects_an_int32_grad_loss():
    index_q, weights, index_k, attn_score, attn_l1norm, index_score, index_lse, _ = _inputs()
    grad_loss = torch.ones((), device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="does not support problem"):
        dsa_binding.indexer_bwd_dense(
            index_q=index_q,
            weights=weights,
            index_k=index_k,
            attn_score=attn_score,
            attn_l1norm=attn_l1norm,
            index_score=index_score,
            index_lse=index_lse,
            grad_loss=grad_loss,
        )


def test_layer_refuses_q_causal_offsets_without_cu_seqlens():
    index_q, weights, index_k, attn_score, attn_l1norm, index_score, index_lse, grad_loss = _inputs()
    offsets = torch.zeros(1, device="cuda", dtype=torch.int32)
    with pytest.raises(ValueError, match="q_causal_offsets requires cu_seqlens_q and cu_seqlens_k"):
        dsa_layer.dense_indexer_backward_wrapper(
            index_q.squeeze(0),
            weights.squeeze(0),
            index_k.squeeze(0),
            attn_score.squeeze(0),
            attn_l1norm.squeeze(0),
            index_score.squeeze(0),
            index_lse.squeeze(0),
            q_causal_offsets=offsets,
            grad_loss=grad_loss,
        )


def test_layer_refuses_a_thd_call_missing_cu_seqlens_k():
    index_q, weights, index_k, attn_score, attn_l1norm, index_score, index_lse, grad_loss = _inputs()
    cu = torch.tensor([0, 8, 16], device="cuda", dtype=torch.int32)
    with pytest.raises(ValueError, match="THD mode requires"):
        dsa_layer.dense_indexer_backward_wrapper(
            index_q.transpose(0, 1).reshape(16, 4, 32),
            weights.transpose(0, 1).reshape(16, 4),
            index_k.transpose(0, 1).reshape(32, 32),
            attn_score.transpose(0, 1).reshape(16, 16),
            attn_l1norm.transpose(0, 1).reshape(16),
            index_score.transpose(0, 1).reshape(16, 16),
            index_lse.transpose(0, 1).reshape(16),
            cu_seqlens_q=cu,
            grad_loss=grad_loss,
        )
