# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""API behaviour of the fused sparse attention forward with indexer statistics.

Covers the layer's ``sparse_attn_fwd_indexer`` and the binding's ``sparse_attn_fwd_indexer``:
the four documented outputs, ``indexer_topk``, ``topk_length``, and the rejected inputs,
including the layer's refusal of ``indexer_topk`` values below one.
"""

import pytest
import torch

import flash_train.flash_train_torch.dsa as dsa_binding
import flash_train.pytorch.dsa as dsa_layer

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="no visible HCU device")


def _rand(*shape, dtype=torch.float32, seed=0):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(*shape, device="cuda", generator=generator).to(dtype)


def _inputs(tokens=8, heads=4, head_dim=512, kv_tokens=16, topk=16, dtype=torch.bfloat16, seed=5):
    q = _rand(tokens, heads, head_dim, dtype=dtype, seed=seed)
    kv = _rand(kv_tokens, head_dim, dtype=dtype, seed=seed + 1)
    attn_sink = _rand(heads, seed=seed + 2)
    generator = torch.Generator(device="cuda").manual_seed(seed + 3)
    topk_idxs = torch.randint(0, kv_tokens, (tokens, topk), device="cuda", generator=generator, dtype=torch.int32)
    return q, kv, attn_sink, topk_idxs


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_layer_returns_the_four_documented_outputs(dtype):
    q, kv, attn_sink, topk_idxs = _inputs(dtype=dtype)
    out, max_logits, lse, lse_indexer = dsa_layer.sparse_attn_fwd_indexer(q, kv, attn_sink, topk_idxs, indexer_topk=8)
    assert out.shape == (8, 4, 512)
    assert out.dtype == dtype and out.is_cuda
    for value in (max_logits, lse, lse_indexer):
        assert value.shape == (8, 4)
        assert value.dtype == torch.float32
        assert value.is_cuda


def test_layer_returns_a_narrow_d_v():
    q, kv, attn_sink, topk_idxs = _inputs()
    out, max_logits, lse, lse_indexer = dsa_layer.sparse_attn_fwd_indexer(
        q, kv, attn_sink, topk_idxs, softmax_scale=0.125, d_v=128, indexer_topk=4
    )
    assert out.shape == (8, 4, 128)
    assert max_logits.shape == lse.shape == lse_indexer.shape == (8, 4)


def test_layer_accepts_topk_length():
    q, kv, attn_sink, topk_idxs = _inputs()
    topk_length = torch.full((8,), topk_idxs.shape[1] // 2, device="cuda", dtype=torch.int32)
    out, max_logits, lse, lse_indexer = dsa_layer.sparse_attn_fwd_indexer(
        q, kv, attn_sink, topk_idxs, indexer_topk=8, topk_length=topk_length
    )
    assert out.shape == (8, 4, 512)


@pytest.mark.parametrize("indexer_topk", [-1, 0])
def test_layer_refuses_indexer_topk_below_one(indexer_topk):
    q, kv, attn_sink, topk_idxs = _inputs()
    if indexer_topk < 0:
        with pytest.raises(ValueError, match="indexer_topk must be non-negative"):
            dsa_layer.sparse_attn_fwd_indexer(q, kv, attn_sink, topk_idxs, indexer_topk=indexer_topk)
    else:
        with pytest.raises(ValueError, match="Call sparse_attn_forward instead of sparse_attn_fwd_indexer"):
            dsa_layer.sparse_attn_fwd_indexer(q, kv, attn_sink, topk_idxs, indexer_topk=indexer_topk)


def test_layer_accepts_a_three_dimensional_kv_cache():
    q, kv, attn_sink, topk_idxs = _inputs()
    out, max_logits, lse, lse_indexer = dsa_layer.sparse_attn_fwd_indexer(
        q, kv.unsqueeze(1), attn_sink, topk_idxs, indexer_topk=8
    )
    assert out.shape == (8, 4, 512)
    assert lse_indexer.shape == (8, 4)


def test_layer_runs_on_a_non_default_stream():
    q, kv, attn_sink, topk_idxs = _inputs()
    expected = dsa_layer.sparse_attn_fwd_indexer(q, kv, attn_sink, topk_idxs, indexer_topk=8)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        actual = dsa_layer.sparse_attn_fwd_indexer(q, kv, attn_sink, topk_idxs, indexer_topk=8)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    assert torch.equal(actual[0], expected[0])
    assert torch.equal(actual[3], expected[3])


def test_binding_returns_the_four_documented_outputs():
    q, kv, attn_sink, topk_idxs = _inputs()
    result = dsa_binding.sparse_attn_fwd_indexer(
        q=q, kv=kv, attn_sink=attn_sink, topk_idxs=topk_idxs, d_v=128, indexer_topk=8
    )
    assert len(result) == 4
    assert result[0].shape == (8, 4, 128) and result[0].dtype == q.dtype
    assert result[1].shape == (8, 4) and result[1].dtype == torch.float32
    assert result[2].shape == (8, 4) and result[2].dtype == torch.float32
    assert result[3].shape == (8, 4) and result[3].dtype == torch.float32


def test_binding_treats_minus_one_slots_as_unused():
    q, kv, attn_sink, topk_idxs = _inputs(topk=16)
    topk_idxs[:, 8:] = -1
    out, max_logits, lse, lse_indexer = dsa_binding.sparse_attn_fwd_indexer(
        q=q, kv=kv, attn_sink=attn_sink, topk_idxs=topk_idxs, d_v=64, indexer_topk=4
    )
    assert out.shape == (8, 4, 64)
    assert max_logits.shape == lse.shape == lse_indexer.shape == (8, 4)


def test_binding_rejects_a_cpu_tensor():
    q, kv, attn_sink, topk_idxs = _inputs()
    with pytest.raises(ValueError, match="sparse_attn_fwd_indexer: kv must be a tensor on a cuda device"):
        dsa_binding.sparse_attn_fwd_indexer(q=q, kv=kv.cpu(), attn_sink=attn_sink, topk_idxs=topk_idxs, indexer_topk=8)


def test_binding_rejects_a_non_contiguous_tensor():
    q, kv, attn_sink, topk_idxs = _inputs()
    scattered = torch.empty(8, 32, device="cuda", dtype=torch.int32)
    topk_view = scattered[:, :16]
    topk_view.copy_(topk_idxs)
    assert not topk_view.is_contiguous()
    with pytest.raises(ValueError, match="non-contiguous"):
        dsa_binding.sparse_attn_fwd_indexer(q=q, kv=kv, attn_sink=attn_sink, topk_idxs=topk_view, indexer_topk=8)


def test_binding_rejects_a_wrong_rank_q():
    q, kv, attn_sink, topk_idxs = _inputs()
    with pytest.raises(RuntimeError, match="q must be"):
        dsa_binding.sparse_attn_fwd_indexer(
            q=q.reshape(32, q.shape[-1]), kv=kv, attn_sink=attn_sink, topk_idxs=topk_idxs, indexer_topk=8
        )


def test_binding_rejects_an_int64_selection():
    q, kv, attn_sink, topk_idxs = _inputs()
    with pytest.raises(RuntimeError, match="topk_indices must be INT32"):
        dsa_binding.sparse_attn_fwd_indexer(
            q=q, kv=kv, attn_sink=attn_sink, topk_idxs=topk_idxs.to(torch.int64), indexer_topk=8
        )


def test_binding_rejects_a_topk_length_off_the_row_count():
    q, kv, attn_sink, topk_idxs = _inputs()
    topk_length = torch.full((7,), 4, device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="dimension 0 of topk_length must equal dimension 0 of q"):
        dsa_binding.sparse_attn_fwd_indexer(
            q=q, kv=kv, attn_sink=attn_sink, topk_idxs=topk_idxs, indexer_topk=8, topk_length=topk_length
        )


def test_binding_rejects_a_non_finite_softmax_scale():
    q, kv, attn_sink, topk_idxs = _inputs()
    with pytest.raises(RuntimeError, match="softmax_scale must be finite"):
        dsa_binding.sparse_attn_fwd_indexer(
            q=q, kv=kv, attn_sink=attn_sink, topk_idxs=topk_idxs, indexer_topk=8, softmax_scale=float("inf")
        )


def test_binding_rejects_unsupported_storage_dtypes():
    q, kv, attn_sink, topk_idxs = _inputs()
    with pytest.raises(RuntimeError, match="does not support problem"):
        dsa_binding.sparse_attn_fwd_indexer(
            q=q.to(torch.float64), kv=kv, attn_sink=attn_sink, topk_idxs=topk_idxs, indexer_topk=8
        )
