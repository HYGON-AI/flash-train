# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""API behaviour of the sparse attention forward, ``sparse_attn_fwd``.

Covers the layer's ``sparse_attn_forward`` and the binding's ``sparse_attn_fwd``: output shapes,
dtypes and devices, the optional ``topk_length``, the two KV layouts, ``d_v``, unused selection
slots, non-contiguous inputs through the layer, and the rejected inputs.
"""

import pytest
import torch

import flash_train.flash_train_torch.dsa as dsa_binding
import flash_train.pytorch.dsa as dsa_layer

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="no visible HCU device")


def _rand(*shape, dtype=torch.float32, seed=0):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(*shape, device="cuda", generator=generator).to(dtype)


def _inputs(tokens=8, heads=4, head_dim=512, kv_tokens=16, topk=8, dtype=torch.bfloat16, seed=5):
    q = _rand(tokens, heads, head_dim, dtype=dtype, seed=seed)
    kv = _rand(kv_tokens, head_dim, dtype=dtype, seed=seed + 1)
    attn_sink = _rand(heads, seed=seed + 2)
    generator = torch.Generator(device="cuda").manual_seed(seed + 3)
    topk_idxs = torch.randint(0, kv_tokens, (tokens, topk), device="cuda", generator=generator, dtype=torch.int32)
    return q, kv, attn_sink, topk_idxs


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_layer_returns_out_in_q_dtype_and_a_fp32_lse(dtype):
    q, kv, attn_sink, topk_idxs = _inputs(dtype=dtype)
    out, lse = dsa_layer.sparse_attn_forward(q, kv, attn_sink, topk_idxs)
    assert out.shape == (8, 4, 512)
    assert out.dtype == dtype and out.is_cuda
    assert lse.shape == (8, 4)
    assert lse.dtype == torch.float32 and lse.is_cuda


def test_layer_defaults_and_explicit_parameters():
    q, kv, attn_sink, topk_idxs = _inputs()
    default = dsa_layer.sparse_attn_forward(q, kv, attn_sink, topk_idxs)
    explicit = dsa_layer.sparse_attn_forward(q, kv, attn_sink, topk_idxs, softmax_scale=0.125, d_v=128)
    assert default[0].shape == (8, 4, 512)
    assert explicit[0].shape == (8, 4, 128)
    assert explicit[0].dtype == q.dtype
    assert explicit[1].shape == (8, 4)


def test_layer_accepts_topk_length():
    q, kv, attn_sink, topk_idxs = _inputs()
    topk_length = torch.full((8,), topk_idxs.shape[1] // 2, device="cuda", dtype=torch.int32)
    out, lse = dsa_layer.sparse_attn_forward(q, kv, attn_sink, topk_idxs, topk_length=topk_length)
    assert out.shape == (8, 4, 512)
    assert lse.shape == (8, 4)


def test_binding_accepts_a_three_dimensional_kv_cache():
    q, kv, attn_sink, topk_idxs = _inputs()
    result = dsa_binding.sparse_attn_fwd(q=q, kv=kv.unsqueeze(1), attn_sink=attn_sink, topk_idxs=topk_idxs, d_v=128)
    assert len(result) == 2
    assert result[0].shape == (8, 4, 128)
    assert result[1].shape == (8, 4)


def test_binding_treats_minus_one_slots_as_unused():
    q, kv, attn_sink, topk_idxs = _inputs(topk=8)
    topk_idxs[:, 4:] = -1
    out, lse = dsa_binding.sparse_attn_fwd(q=q, kv=kv, attn_sink=attn_sink, topk_idxs=topk_idxs, d_v=64)
    assert out.shape == (8, 4, 64)
    assert lse.shape == (8, 4)


def test_layer_accepts_non_contiguous_inputs():
    q, kv, attn_sink, topk_idxs = _inputs()
    width = q.shape[-1]
    scattered = _rand(4, 8, 2 * width, dtype=q.dtype, seed=71)
    q_view = scattered.permute(1, 0, 2)[:, :, :width]
    q_view.copy_(q)
    assert not q_view.is_contiguous()
    expected = dsa_layer.sparse_attn_forward(q, kv, attn_sink, topk_idxs)
    actual = dsa_layer.sparse_attn_forward(q_view, kv, attn_sink, topk_idxs)
    assert torch.equal(actual[0], expected[0])
    assert torch.equal(actual[1], expected[1])


def test_layer_runs_on_a_non_default_stream():
    q, kv, attn_sink, topk_idxs = _inputs()
    expected = dsa_layer.sparse_attn_forward(q, kv, attn_sink, topk_idxs)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        actual = dsa_layer.sparse_attn_forward(q, kv, attn_sink, topk_idxs)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    assert torch.equal(actual[0], expected[0])
    assert torch.equal(actual[1], expected[1])


def test_binding_rejects_a_zero_d_v():
    q, kv, attn_sink, topk_idxs = _inputs()
    with pytest.raises(ValueError, match="sparse_attn_fwd: d_v must be positive"):
        dsa_binding.sparse_attn_fwd(q=q, kv=kv, attn_sink=attn_sink, topk_idxs=topk_idxs, d_v=0)


def test_binding_rejects_a_cpu_tensor():
    q, kv, attn_sink, topk_idxs = _inputs()
    with pytest.raises(ValueError, match="sparse_attn_fwd: q must be a tensor on a cuda device"):
        dsa_binding.sparse_attn_fwd(q=q.cpu(), kv=kv, attn_sink=attn_sink, topk_idxs=topk_idxs)


def test_binding_rejects_a_non_contiguous_tensor():
    q, kv, attn_sink, topk_idxs = _inputs()
    kv = torch.empty(16, 256, device="cuda", dtype=kv.dtype)[:, :128]
    kv.copy_(_rand(16, 128, dtype=kv.dtype, seed=73))
    assert not kv.is_contiguous()
    with pytest.raises(ValueError, match="non-contiguous"):
        dsa_binding.sparse_attn_fwd(q=q, kv=kv, attn_sink=attn_sink, topk_idxs=topk_idxs)


def test_binding_rejects_a_wrong_rank_q():
    q, kv, attn_sink, topk_idxs = _inputs()
    with pytest.raises(RuntimeError, match="q must be"):
        dsa_binding.sparse_attn_fwd(q=q[0], kv=kv, attn_sink=attn_sink, topk_idxs=topk_idxs)


def test_binding_rejects_a_kv_cache_of_the_wrong_rank():
    q, kv, attn_sink, topk_idxs = _inputs()
    with pytest.raises(RuntimeError, match="kv must be"):
        dsa_binding.sparse_attn_fwd(q=q, kv=kv.reshape(-1), attn_sink=attn_sink, topk_idxs=topk_idxs)


def test_binding_rejects_an_fp16_attn_sink():
    q, kv, attn_sink, topk_idxs = _inputs()
    with pytest.raises(RuntimeError, match="attn_sink must be FP32"):
        dsa_binding.sparse_attn_fwd(q=q, kv=kv, attn_sink=attn_sink.to(torch.float16), topk_idxs=topk_idxs)


def test_binding_rejects_an_attn_sink_off_the_head_count():
    q, kv, attn_sink, topk_idxs = _inputs()
    short = _rand(q.shape[1] - 1, seed=77)
    with pytest.raises(RuntimeError, match="dimension 0 of attn_sink must equal dimension 1 of q"):
        dsa_binding.sparse_attn_fwd(q=q, kv=kv, attn_sink=short, topk_idxs=topk_idxs)


def test_binding_rejects_an_int64_selection():
    q, kv, attn_sink, topk_idxs = _inputs()
    with pytest.raises(RuntimeError, match="topk_indices must be INT32"):
        dsa_binding.sparse_attn_fwd(q=q, kv=kv, attn_sink=attn_sink, topk_idxs=topk_idxs.to(torch.int64))


def test_binding_rejects_an_int64_topk_length():
    q, kv, attn_sink, topk_idxs = _inputs()
    topk_length = torch.full((8,), 4, device="cuda", dtype=torch.int64)
    with pytest.raises(RuntimeError, match="topk_length must be INT32"):
        dsa_binding.sparse_attn_fwd(q=q, kv=kv, attn_sink=attn_sink, topk_idxs=topk_idxs, topk_length=topk_length)


def test_binding_rejects_a_topk_length_off_the_row_count():
    q, kv, attn_sink, topk_idxs = _inputs()
    topk_length = torch.full((7,), 4, device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="dimension 0 of topk_length must equal dimension 0 of q"):
        dsa_binding.sparse_attn_fwd(q=q, kv=kv, attn_sink=attn_sink, topk_idxs=topk_idxs, topk_length=topk_length)


def test_binding_rejects_a_non_finite_softmax_scale():
    q, kv, attn_sink, topk_idxs = _inputs()
    with pytest.raises(RuntimeError, match="softmax_scale must be finite"):
        dsa_binding.sparse_attn_fwd(q=q, kv=kv, attn_sink=attn_sink, topk_idxs=topk_idxs, softmax_scale=float("nan"))


@pytest.mark.parametrize("dtype", [torch.int32, torch.float64])
def test_binding_rejects_unsupported_storage_dtypes(dtype):
    q, kv, attn_sink, topk_idxs = _inputs()
    with pytest.raises(RuntimeError, match="does not support problem"):
        dsa_binding.sparse_attn_fwd(q=q.to(dtype), kv=kv, attn_sink=attn_sink, topk_idxs=topk_idxs)


def test_binding_accepts_mixed_storage_dtypes():
    """A supported dtype mix runs: BF16 queries over FP16 keys and FP32 sinks."""
    q, kv, attn_sink, topk_idxs = _inputs()
    out, lse = dsa_binding.sparse_attn_fwd(q=q, kv=kv.to(torch.float16), attn_sink=attn_sink, topk_idxs=topk_idxs)
    assert out.dtype == q.dtype
    assert lse.dtype == torch.float32
