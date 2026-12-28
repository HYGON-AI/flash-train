# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""API behaviour of the recomputed sparse attention target, ``sparse_attn_target``.

Covers the layer's ``sparse_attn_score_recompute_wrapper`` (including the ``topk_length``
slot masking it applies before the call) and the binding's ``sparse_attn_target``: documented
outputs, both selection conventions, unused slots, and the rejected inputs.
"""

import pytest
import torch

import flash_train.flash_train_torch.dsa as dsa_binding
import flash_train.pytorch.dsa as dsa_layer

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="no visible HCU device")


def _rand(*shape, dtype=torch.float32, seed=0):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(*shape, device="cuda", generator=generator).to(dtype)


def _inputs(batch=2, seq_q=8, seq_k=16, heads=4, head_dim=32, topk=8, dtype=torch.bfloat16, seed=17):
    q = _rand(batch, seq_q, heads, head_dim, dtype=dtype, seed=seed)
    k = _rand(batch, seq_k, head_dim, dtype=dtype, seed=seed + 1)
    lse = _rand(batch, seq_q, heads, seed=seed + 2)
    generator = torch.Generator(device="cuda").manual_seed(seed + 3)
    topk_idxs = torch.randint(0, seq_k, (batch, seq_q, topk), device="cuda", generator=generator, dtype=torch.int32)
    return q, k, lse, topk_idxs


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_layer_returns_a_fp32_target(dtype):
    q, k, lse, topk_idxs = _inputs(dtype=dtype)
    result = dsa_layer.sparse_attn_score_recompute_wrapper(q, k, lse, topk_idxs, 0.25)
    assert set(result) == {"target"}
    target = result["target"]
    assert target.shape == topk_idxs.shape
    assert target.dtype == torch.float32 and target.is_cuda


def test_layer_default_scale_and_sm_scale_override_both_run():
    q, k, lse, topk_idxs = _inputs()
    default = dsa_layer.sparse_attn_score_recompute_wrapper(q, k, lse, topk_idxs)
    override = dsa_layer.sparse_attn_score_recompute_wrapper(q, k, lse, topk_idxs, 1.0, sm_scale=0.5)
    assert default["target"].shape == topk_idxs.shape
    assert override["target"].shape == topk_idxs.shape


@pytest.mark.parametrize("topk_indices_global", [False, True])
def test_layer_accepts_both_selection_conventions(topk_indices_global):
    q, k, lse, topk_idxs = _inputs()
    if topk_indices_global:
        topk_idxs = topk_idxs + k.shape[1]
    result = dsa_layer.sparse_attn_score_recompute_wrapper(
        q, k, lse, topk_idxs, 0.25, topk_indices_global=topk_indices_global
    )
    assert result["target"].shape == topk_idxs.shape


def test_layer_masks_the_slots_past_topk_length():
    """A ``topk_length`` argument masks the slots it counts out, as -1 would."""
    q, k, lse, topk_idxs = _inputs()
    before = topk_idxs.clone()
    topk_length = torch.full(topk_idxs.shape[:-1], topk_idxs.shape[-1] // 2, device="cuda", dtype=torch.int32)
    with_length = dsa_layer.sparse_attn_score_recompute_wrapper(q, k, lse, topk_idxs, 0.25, topk_length=topk_length)
    positions = torch.arange(topk_idxs.shape[-1], device="cuda")
    masked = topk_idxs.masked_fill(positions >= topk_length.unsqueeze(-1), -1)
    explicit = dsa_layer.sparse_attn_score_recompute_wrapper(q, k, lse, masked, 0.25)
    torch.testing.assert_close(with_length["target"], explicit["target"], rtol=2e-2, atol=2e-2)
    assert torch.equal(topk_idxs, before)  # the caller's tensor is never rewritten
    assert not torch.equal(topk_idxs, masked)


def test_layer_accepts_zero_and_negative_topk_lengths():
    q, k, lse, topk_idxs = _inputs()
    topk_length = torch.tensor([[0, 2, -1, 8, 0, 8, 8, 8]] * 2, device="cuda", dtype=torch.int32)
    result = dsa_layer.sparse_attn_score_recompute_wrapper(q, k, lse, topk_idxs, 0.25, topk_length=topk_length)
    assert result["target"].shape == topk_idxs.shape


def test_layer_refuses_a_topk_length_off_the_row_shape():
    q, k, lse, topk_idxs = _inputs()
    topk_length = torch.full((2, 1), 4, device="cuda", dtype=torch.int32)
    with pytest.raises(ValueError, match="topk_length must match the top-k row dimensions"):
        dsa_layer.sparse_attn_score_recompute_wrapper(q, k, lse, topk_idxs, 0.25, topk_length=topk_length)


def test_layer_accepts_non_contiguous_inputs():
    q, k, lse, topk_idxs = _inputs()
    scattered = _rand(4, 2, 8, 64, dtype=q.dtype, seed=85)
    q_view = scattered.permute(1, 2, 0, 3)[:, :, :, :32]
    q_view.copy_(q)
    assert not q_view.is_contiguous()
    expected = dsa_layer.sparse_attn_score_recompute_wrapper(q, k, lse, topk_idxs, 0.25)
    actual = dsa_layer.sparse_attn_score_recompute_wrapper(q_view, k, lse, topk_idxs, 0.25)
    torch.testing.assert_close(actual["target"], expected["target"], rtol=2e-2, atol=2e-2)


def test_layer_runs_on_a_non_default_stream():
    q, k, lse, topk_idxs = _inputs()
    expected = dsa_layer.sparse_attn_score_recompute_wrapper(q, k, lse, topk_idxs, 0.25)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        actual = dsa_layer.sparse_attn_score_recompute_wrapper(q, k, lse, topk_idxs, 0.25)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    torch.testing.assert_close(actual["target"], expected["target"], rtol=2e-2, atol=2e-2)


def test_binding_returns_a_fp32_target():
    q, k, lse, topk_idxs = _inputs()
    target = dsa_binding.sparse_attn_target(q=q, k=k, lse=lse, topk_idxs=topk_idxs, softmax_scale=0.25)
    assert target.shape == topk_idxs.shape
    assert target.dtype == torch.float32 and target.is_cuda


def test_binding_treats_minus_one_slots_as_unused():
    q, k, lse, topk_idxs = _inputs(topk=8)
    topk_idxs[:, :, 4:] = -1
    target = dsa_binding.sparse_attn_target(q=q, k=k, lse=lse, topk_idxs=topk_idxs)
    assert target.shape == topk_idxs.shape


def test_binding_rejects_a_cpu_tensor():
    q, k, lse, topk_idxs = _inputs()
    with pytest.raises(ValueError, match="sparse_attn_target: lse must be a tensor on a cuda device"):
        dsa_binding.sparse_attn_target(q=q, k=k, lse=lse.cpu(), topk_idxs=topk_idxs)


def test_binding_rejects_a_non_contiguous_tensor():
    q, k, lse, topk_idxs = _inputs()
    k = torch.empty(2, 16, 64, device="cuda", dtype=k.dtype)[:, :, :32]
    k.copy_(_rand(2, 16, 32, dtype=k.dtype, seed=87))
    assert not k.is_contiguous()
    with pytest.raises(ValueError, match="non-contiguous"):
        dsa_binding.sparse_attn_target(q=q, k=k, lse=lse, topk_idxs=topk_idxs)


def test_binding_rejects_a_wrong_rank_k():
    q, k, lse, topk_idxs = _inputs()
    with pytest.raises(RuntimeError, match="k must be"):
        dsa_binding.sparse_attn_target(q=q, k=k.unsqueeze(-2), lse=lse, topk_idxs=topk_idxs)


def test_binding_rejects_an_int64_selection():
    q, k, lse, topk_idxs = _inputs()
    with pytest.raises(RuntimeError, match="topk_indices must be INT32"):
        dsa_binding.sparse_attn_target(q=q, k=k, lse=lse, topk_idxs=topk_idxs.to(torch.int64))


def test_binding_rejects_a_zero_selection_width():
    q, k, lse, _ = _inputs()
    with pytest.raises(RuntimeError, match="dimension 2 of topk_indices must be positive"):
        dsa_binding.sparse_attn_target(
            q=q, k=k, lse=lse, topk_idxs=torch.zeros(2, 8, 0, device="cuda", dtype=torch.int32)
        )


def test_binding_rejects_an_lse_off_q():
    q, k, lse, topk_idxs = _inputs()
    short = _rand(2, 7, 4, seed=91)
    with pytest.raises(RuntimeError, match="dimension 1 of lse must equal dimension 1 of q"):
        dsa_binding.sparse_attn_target(q=q, k=k, lse=short, topk_idxs=topk_idxs)


@pytest.mark.parametrize("dtype", [torch.int32, torch.float64])
def test_binding_rejects_unsupported_storage_dtypes(dtype):
    q, k, lse, topk_idxs = _inputs()
    with pytest.raises(RuntimeError, match="does not support problem"):
        dsa_binding.sparse_attn_target(q=q.to(dtype), k=k, lse=lse, topk_idxs=topk_idxs)
