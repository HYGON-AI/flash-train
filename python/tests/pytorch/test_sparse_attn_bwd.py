# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""API behaviour of the sparse attention backward, ``sparse_attn_bwd``.

Covers the layer's ``sparse_attention_backward_wrapper`` and the binding's ``sparse_attn_bwd``:
the three documented gradients, the optional ``topk_length``, the two KV layouts, non-contiguous
``dout`` through the layer, and the rejected inputs.
"""

import pytest
import torch

import flash_train.flash_train_torch.dsa as dsa_binding
import flash_train.pytorch.dsa as dsa_layer

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="no visible HCU device")


def _rand(*shape, dtype=torch.float32, seed=0):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(*shape, device="cuda", generator=generator).to(dtype)


def _inputs(tokens=8, heads=4, head_dim=128, kv_tokens=16, topk=8, dtype=torch.bfloat16, seed=5):
    q = _rand(tokens, heads, head_dim, dtype=dtype, seed=seed)
    kv = _rand(kv_tokens, head_dim, dtype=dtype, seed=seed + 1)
    attn_sink = _rand(heads, seed=seed + 2)
    generator = torch.Generator(device="cuda").manual_seed(seed + 3)
    topk_idxs = torch.randint(0, kv_tokens, (tokens, topk), device="cuda", generator=generator, dtype=torch.int32)
    out = _rand(tokens, heads, head_dim, dtype=dtype, seed=seed + 4)
    dout = _rand(tokens, heads, head_dim, dtype=dtype, seed=seed + 5)
    lse = _rand(tokens, heads, seed=seed + 6)
    return q, kv, out, dout, lse, attn_sink, topk_idxs


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_layer_returns_the_three_documented_gradients(dtype):
    q, kv, out, dout, lse, attn_sink, topk_idxs = _inputs(dtype=dtype)
    result = dsa_layer.sparse_attention_backward_wrapper(q, kv, out, dout, lse, attn_sink, topk_idxs)
    assert set(result) == {"dq", "dkv", "d_sink"}
    assert result["dq"].shape == q.shape and result["dq"].dtype == dtype
    assert result["dkv"].shape == kv.shape and result["dkv"].dtype == dtype
    assert result["d_sink"].shape == attn_sink.shape
    assert result["d_sink"].dtype == torch.float32
    for value in result.values():
        assert value.is_cuda


def test_layer_explicit_softmax_scale_runs():
    q, kv, out, dout, lse, attn_sink, topk_idxs = _inputs()
    result = dsa_layer.sparse_attention_backward_wrapper(
        q, kv, out, dout, lse, attn_sink, topk_idxs, softmax_scale=0.125
    )
    assert result["dq"].shape == q.shape


def test_layer_accepts_topk_length():
    q, kv, out, dout, lse, attn_sink, topk_idxs = _inputs()
    topk_length = torch.full((8,), topk_idxs.shape[1] // 2, device="cuda", dtype=torch.int32)
    result = dsa_layer.sparse_attention_backward_wrapper(
        q, kv, out, dout, lse, attn_sink, topk_idxs, topk_length=topk_length
    )
    assert result["dkv"].shape == kv.shape


def test_layer_accepts_a_three_dimensional_kv_cache():
    q, kv, out, dout, lse, attn_sink, topk_idxs = _inputs()
    result = dsa_layer.sparse_attention_backward_wrapper(q, kv.unsqueeze(1), out, dout, lse, attn_sink, topk_idxs)
    assert result["dkv"].shape == (kv.shape[0], 1, kv.shape[1])


def test_layer_packs_a_head_major_dout():
    """A transposed ``dout`` view is accepted and equals the contiguous call."""
    q, kv, out, dout, lse, attn_sink, topk_idxs = _inputs(tokens=257)
    scattered = _rand(4, 257, 128, dtype=dout.dtype, seed=81)
    dout_view = scattered.permute(1, 0, 2)
    dout_view.copy_(dout)
    assert not dout_view.is_contiguous()
    expected = dsa_layer.sparse_attention_backward_wrapper(q, kv, out, dout.contiguous(), lse, attn_sink, topk_idxs)
    actual = dsa_layer.sparse_attention_backward_wrapper(q, kv, out, dout_view, lse, attn_sink, topk_idxs)
    torch.testing.assert_close(actual["dq"], expected["dq"], rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(actual["dkv"], expected["dkv"], rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(actual["d_sink"], expected["d_sink"], rtol=2e-2, atol=2e-2)


def test_layer_runs_on_a_non_default_stream():
    q, kv, out, dout, lse, attn_sink, topk_idxs = _inputs()
    expected = dsa_layer.sparse_attention_backward_wrapper(q, kv, out, dout, lse, attn_sink, topk_idxs)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        actual = dsa_layer.sparse_attention_backward_wrapper(q, kv, out, dout, lse, attn_sink, topk_idxs)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    for name in ("dq", "dkv", "d_sink"):
        torch.testing.assert_close(actual[name], expected[name], rtol=2e-2, atol=2e-2)


def test_binding_returns_the_three_documented_gradients():
    q, kv, out, dout, lse, attn_sink, topk_idxs = _inputs()
    dq, dkv, dsink = dsa_binding.sparse_attn_bwd(
        q=q, kv=kv, out=out, dout=dout, lse=lse, attn_sink=attn_sink, topk_idxs=topk_idxs
    )
    assert dq.shape == q.shape and dq.dtype == q.dtype
    assert dkv.shape == kv.shape and dkv.dtype == kv.dtype
    assert dsink.shape == attn_sink.shape and dsink.dtype == torch.float32


def test_binding_rejects_a_cpu_tensor():
    q, kv, out, dout, lse, attn_sink, topk_idxs = _inputs()
    with pytest.raises(ValueError, match="sparse_attn_bwd: out must be a tensor on a cuda device"):
        dsa_binding.sparse_attn_bwd(
            q=q, kv=kv, out=out.cpu(), dout=dout, lse=lse, attn_sink=attn_sink, topk_idxs=topk_idxs
        )


def test_binding_rejects_a_non_contiguous_tensor():
    q, kv, out, dout, lse, attn_sink, topk_idxs = _inputs()
    scattered = _rand(4, 8, 256, dtype=out.dtype, seed=83)
    out_view = scattered.permute(1, 0, 2)[:, :, :128]
    out_view.copy_(out)
    assert not out_view.is_contiguous()
    with pytest.raises(ValueError, match="non-contiguous"):
        dsa_binding.sparse_attn_bwd(
            q=q, kv=kv, out=out_view, dout=dout, lse=lse, attn_sink=attn_sink, topk_idxs=topk_idxs
        )


def test_binding_rejects_a_wrong_rank_dout():
    q, kv, out, dout, lse, attn_sink, topk_idxs = _inputs()
    with pytest.raises(RuntimeError, match="dout must be"):
        dsa_binding.sparse_attn_bwd(
            q=q, kv=kv, out=out, dout=dout.reshape(32, 128), lse=lse, attn_sink=attn_sink, topk_idxs=topk_idxs
        )


def test_binding_rejects_an_fp16_lse():
    q, kv, out, dout, lse, attn_sink, topk_idxs = _inputs()
    with pytest.raises(RuntimeError, match="lse must be FP32"):
        dsa_binding.sparse_attn_bwd(
            q=q, kv=kv, out=out, dout=dout, lse=lse.to(torch.float16), attn_sink=attn_sink, topk_idxs=topk_idxs
        )


def test_binding_rejects_a_zero_selection_width():
    q, kv, out, dout, lse, attn_sink, _ = _inputs()
    empty = torch.zeros(8, 0, device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="dimension 1 of topk_indices must be positive"):
        dsa_binding.sparse_attn_bwd(q=q, kv=kv, out=out, dout=dout, lse=lse, attn_sink=attn_sink, topk_idxs=empty)


def test_binding_rejects_a_topk_length_off_the_row_count():
    q, kv, out, dout, lse, attn_sink, topk_idxs = _inputs()
    topk_length = torch.full((7,), 4, device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="dimension 0 of topk_length must equal dimension 0 of q"):
        dsa_binding.sparse_attn_bwd(
            q=q,
            kv=kv,
            out=out,
            dout=dout,
            lse=lse,
            attn_sink=attn_sink,
            topk_idxs=topk_idxs,
            topk_length=topk_length,
        )


def test_binding_rejects_a_non_finite_softmax_scale():
    q, kv, out, dout, lse, attn_sink, topk_idxs = _inputs()
    with pytest.raises(RuntimeError, match="softmax_scale must be finite"):
        dsa_binding.sparse_attn_bwd(
            q=q,
            kv=kv,
            out=out,
            dout=dout,
            lse=lse,
            attn_sink=attn_sink,
            topk_idxs=topk_idxs,
            softmax_scale=float("nan"),
        )


@pytest.mark.parametrize("dtype", [torch.int32, torch.float64])
def test_binding_rejects_unsupported_storage_dtypes(dtype):
    q, kv, out, dout, lse, attn_sink, topk_idxs = _inputs()
    with pytest.raises(RuntimeError, match="does not support problem"):
        dsa_binding.sparse_attn_bwd(
            q=q.to(dtype),
            kv=kv,
            out=out,
            dout=dout,
            lse=lse,
            attn_sink=attn_sink,
            topk_idxs=topk_idxs,
        )
