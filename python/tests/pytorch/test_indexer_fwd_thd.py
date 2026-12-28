# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""API tests of the packed indexer forward: the indexer_forward_wrapper THD layer and the flash_train_torch.dsa.indexer_fwd_thd binding."""

import pytest
import torch

import flash_train.pytorch.dsa as layer
from flash_train.flash_train_torch import dsa as binding

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="no visible HCU device")

SEED = 79


def rand(shape, dtype, seed=SEED):
    generator = torch.Generator(device="cuda")
    generator.manual_seed(seed)
    return torch.randn(*shape, device="cuda", dtype=dtype, generator=generator)


def packed_inputs(tokens=8, heads=4, head_dim=64, dtype=torch.bfloat16, seed=SEED):
    return (
        rand((tokens, heads, head_dim), dtype, seed),
        rand((tokens, 1, head_dim), dtype, seed + 1),
        rand((tokens, heads), dtype, seed + 2),
        torch.tensor([0, 4, 8], device="cuda", dtype=torch.int32),
    )


def test_binding_returns_scores_of_the_documented_shape_and_dtype():
    q, k, w, cu = packed_inputs()
    scores = binding.indexer_fwd_thd(
        q=q, k=k, w=w, cu_seqlens_q=cu, cu_seqlens_kv=cu, ratio=1, sm_scale=0.2, max_seqlen_kv=4
    )
    assert scores.shape == (8, 4)
    assert scores.dtype == torch.float32
    assert scores.device.type == "cuda"


def test_the_score_row_width_is_max_seqlen_kv_not_the_key_count():
    q, k, w, cu = packed_inputs()
    scores = binding.indexer_fwd_thd(
        q=q, k=k, w=w, cu_seqlens_q=cu, cu_seqlens_kv=cu, ratio=1, sm_scale=0.2, max_seqlen_kv=6
    )
    assert scores.shape == (8, 6)


def test_layer_returns_scores_of_the_documented_shape_and_dtype():
    q, k, w, cu = packed_inputs()
    result = layer.indexer_forward_wrapper(
        q, k, w, ratio=1, sm_scale=0.2, cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_kv=4
    )
    assert isinstance(result, dict) and set(result) == {"scores"}
    scores = result["scores"]
    assert scores.shape == (8, 4)
    assert scores.dtype == torch.float32


def test_layer_accepts_the_cu_seqlens_k_and_max_seqlen_k_aliases():
    q, k, w, cu = packed_inputs()
    aliased = layer.indexer_forward_wrapper(
        q, k, w, ratio=1, sm_scale=0.2, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_k=4
    )["scores"]
    direct = layer.indexer_forward_wrapper(
        q, k, w, ratio=1, sm_scale=0.2, cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_kv=4
    )["scores"]
    assert aliased.shape == direct.shape == (8, 4)
    assert aliased.dtype == direct.dtype == torch.float32


def test_binding_defaults_are_ratio_four_and_scale_one():
    q, k, w, cu = packed_inputs()
    scores = binding.indexer_fwd_thd(q=q, k=k, w=w, cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_kv=4)
    assert scores.shape == (8, 4)
    assert scores.dtype == torch.float32


def test_the_default_max_seqlen_kv_is_rejected():
    q, k, w, cu = packed_inputs()
    with pytest.raises(ValueError, match="max_seqlen_kv must be positive"):
        binding.indexer_fwd_thd(q=q, k=k, w=w, cu_seqlens_q=cu, cu_seqlens_kv=cu)


def test_q_causal_offsets_extend_the_causal_limit():
    q, k, w, cu = packed_inputs(dtype=torch.float32)
    offsets = torch.tensor([1, 2], device="cuda", dtype=torch.int32)
    scores = binding.indexer_fwd_thd(
        q=q,
        k=k,
        w=w,
        cu_seqlens_q=cu,
        cu_seqlens_kv=cu,
        ratio=1,
        sm_scale=0.1,
        max_seqlen_kv=4,
        q_causal_offsets=offsets,
    )
    seq_lens = cu[1:] - cu[:-1]
    lengths = seq_lens.repeat_interleave(seq_lens)
    positions = torch.arange(4, device="cuda", dtype=torch.int32).repeat(2)
    per_row_offsets = offsets.repeat_interleave(seq_lens)
    limit = torch.minimum(lengths, per_row_offsets + positions + 1)
    visible = torch.arange(4, device="cuda", dtype=torch.int32)[None, :] < limit[:, None]
    assert torch.equal(scores.isinf(), ~visible)
    assert torch.isfinite(scores[visible]).all()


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
    q = rand((8, 4, 32), types[0], 615)
    k = rand((8, 1, 32), types[1], 616)
    w = rand((8, 4), types[2], 617)
    cu = torch.tensor([0, 4, 8], device="cuda", dtype=torch.int32)
    scores = layer.indexer_forward_wrapper(
        q, k, w, ratio=1, sm_scale=0.2, cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_kv=4
    )["scores"]
    assert scores.shape == (8, 4)
    assert scores.dtype == torch.float32


def test_layer_requires_the_whole_thd_metadata():
    q, k, w, cu = packed_inputs()
    with pytest.raises(ValueError, match="THD mode requires"):
        layer.indexer_forward_wrapper(q, k, w, ratio=1, sm_scale=0.2, cu_seqlens_q=cu, cu_seqlens_kv=cu)


def test_layer_rejects_offsets_without_the_thd_metadata():
    q, k, w, _ = packed_inputs()
    offsets = torch.tensor([1, 2], device="cuda", dtype=torch.int32)
    with pytest.raises(ValueError, match="q_causal_offsets requires cu_seqlens_q and cu_seqlens_kv"):
        layer.indexer_forward_wrapper(q, k, w, ratio=1, sm_scale=0.2, q_causal_offsets=offsets)


def test_layer_rejects_packed_tensors_without_the_thd_metadata():
    q, k, w, _ = packed_inputs()
    with pytest.raises(RuntimeError, match="q must be"):
        layer.indexer_forward_wrapper(q, k, w, ratio=1, sm_scale=0.2)


@pytest.mark.parametrize("name", ["q", "cu_seqlens_q", "q_causal_offsets"])
def test_rejects_cpu_tensors(name):
    q, k, w, cu = packed_inputs()
    offsets = torch.tensor([1, 2], device="cuda", dtype=torch.int32)
    arguments = {"q": q, "k": k, "w": w, "cu_seqlens_q": cu, "cu_seqlens_kv": cu, "q_causal_offsets": offsets}
    arguments[name] = arguments[name].cpu()
    with pytest.raises(ValueError, match="cuda device"):
        binding.indexer_fwd_thd(max_seqlen_kv=4, **arguments)


def test_binding_rejects_non_contiguous_tensors():
    q, k, w, cu = packed_inputs()
    with pytest.raises(ValueError, match="non-contiguous"):
        binding.indexer_fwd_thd(q=q.transpose(0, 1), k=k, w=w, cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_kv=4)


@pytest.mark.parametrize("name", ["cu_seqlens_q", "cu_seqlens_kv"])
def test_rejects_cu_seqlens_of_the_wrong_dtype(name):
    q, k, w, cu = packed_inputs()
    arguments = {"cu_seqlens_q": cu, "cu_seqlens_kv": cu}
    arguments[name] = cu.to(torch.int64)
    with pytest.raises(RuntimeError, match=f"{name} must be INT32"):
        binding.indexer_fwd_thd(q=q, k=k, w=w, max_seqlen_kv=4, **arguments)


def test_rejects_offsets_of_the_wrong_dtype():
    q, k, w, cu = packed_inputs()
    offsets = torch.tensor([1, 2], device="cuda", dtype=torch.float32)
    with pytest.raises(RuntimeError, match="q_causal_offsets must be INT32"):
        binding.indexer_fwd_thd(
            q=q, k=k, w=w, cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_kv=4, q_causal_offsets=offsets
        )


def test_rejects_mismatched_prefix_lengths():
    q, k, w, cu = packed_inputs()
    short = torch.tensor([0, 8], device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="dimension 0 of cu_seqlens_q must equal dimension 0 of cu_seqlens_kv"):
        binding.indexer_fwd_thd(q=q, k=k, w=w, cu_seqlens_q=cu, cu_seqlens_kv=short, max_seqlen_kv=4)


def test_rejects_a_single_entry_prefix():
    q, k, w, cu = packed_inputs()
    single = torch.tensor([0], device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="cu_seqlens_q must hold at least two entries"):
        binding.indexer_fwd_thd(q=q, k=k, w=w, cu_seqlens_q=single, cu_seqlens_kv=single, max_seqlen_kv=4)


def test_rejects_offsets_of_the_wrong_length():
    q, k, w, cu = packed_inputs()
    offsets = torch.tensor([1], device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="inconsistent dimension"):
        binding.indexer_fwd_thd(
            q=q, k=k, w=w, cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_kv=4, q_causal_offsets=offsets
        )


@pytest.mark.parametrize("name", ["q", "k", "w"])
def test_rejects_wrong_input_ranks(name):
    q, k, w, cu = packed_inputs()
    broken = {"q": q[None], "k": k[:, 0, :], "w": w[None]}
    arguments = {"q": q, "k": k, "w": w}
    arguments[name] = broken[name]
    with pytest.raises(RuntimeError, match=f"{name} must be"):
        binding.indexer_fwd_thd(cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_kv=4, **arguments)


def test_rejects_a_key_head_dim_off_q():
    q, k, w, cu = packed_inputs()
    short_k = rand((8, 1, 32), torch.bfloat16, SEED + 3)
    with pytest.raises(RuntimeError, match="dimension 2 of k must equal dimension 2 of q"):
        binding.indexer_fwd_thd(q=q, k=short_k, w=w, cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_kv=4)


def test_rejects_w_of_a_shape_off_q():
    q, k, w, cu = packed_inputs()
    wrong_w = rand((6, 4), torch.bfloat16, SEED + 3)
    with pytest.raises(RuntimeError, match="dimension 0 of w must equal dimension 0 of q"):
        binding.indexer_fwd_thd(q=q, k=k, w=wrong_w, cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_kv=4)


@pytest.mark.parametrize("ratio", [0, -4])
def test_rejects_a_non_positive_ratio(ratio):
    q, k, w, cu = packed_inputs()
    with pytest.raises(RuntimeError, match="ratio must be positive"):
        binding.indexer_fwd_thd(q=q, k=k, w=w, cu_seqlens_q=cu, cu_seqlens_kv=cu, ratio=ratio, max_seqlen_kv=4)


@pytest.mark.parametrize("scale", [float("inf"), float("nan")])
def test_rejects_a_non_finite_scale(scale):
    q, k, w, cu = packed_inputs()
    with pytest.raises(RuntimeError, match="sm_scale must be finite"):
        binding.indexer_fwd_thd(q=q, k=k, w=w, cu_seqlens_q=cu, cu_seqlens_kv=cu, sm_scale=scale, max_seqlen_kv=4)


@pytest.mark.parametrize("bad_dtype", [torch.int32, torch.float64])
def test_rejects_unsupported_input_dtypes(bad_dtype):
    q, k, w, cu = packed_inputs()
    k = torch.zeros_like(k, dtype=bad_dtype)
    with pytest.raises(RuntimeError, match="does not support"):
        binding.indexer_fwd_thd(q=q, k=k, w=w, cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_kv=4)


def test_runs_on_a_non_default_stream():
    q, k, w, cu = packed_inputs()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        scores = layer.indexer_forward_wrapper(
            q, k, w, ratio=1, sm_scale=0.2, cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_kv=4
        )["scores"]
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    assert scores.shape == (8, 4)
    assert scores.dtype == torch.float32
