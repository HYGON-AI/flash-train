# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""API tests of the packed dense attention score: the dense_attn_score_recompute_wrapper THD layer and the flash_train_torch.dsa.dense_attn_score_thd binding."""

import pytest
import torch

import flash_train.pytorch.dsa as layer
from flash_train.flash_train_torch import dsa as binding

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="no visible HCU device")

SEED = 71


def rand(shape, dtype, seed=SEED):
    generator = torch.Generator(device="cuda")
    generator.manual_seed(seed)
    return torch.randn(*shape, device="cuda", dtype=dtype, generator=generator)


def packed_inputs(tokens=8, heads=4, head_dim=64, dtype=torch.bfloat16, seed=SEED):
    q = rand((tokens, heads, head_dim), dtype, seed)
    k = rand((tokens, 1, head_dim), dtype, seed + 1)
    lse = rand((tokens, heads), torch.float32, seed + 2)
    cu = torch.tensor([0, 4, 8], device="cuda", dtype=torch.int32)
    return q, k, lse, cu


def test_binding_returns_out_and_denom_of_the_documented_shapes_and_dtypes():
    q, k, lse, cu = packed_inputs()
    out, denom = binding.dense_attn_score_thd(
        q=q, k=k, lse=lse, cu_seqlens_q=cu, cu_seqlens_kv=cu, ratio=1, softmax_scale=0.2, max_seqlen_kv=4
    )
    assert out.shape == (8, 4) and out.dtype == torch.float32
    assert denom.shape == (8,) and denom.dtype == torch.float32
    assert out.device.type == "cuda" and denom.device.type == "cuda"


def test_the_score_row_width_is_max_seqlen_kv_not_the_key_count():
    q, k, lse, cu = packed_inputs()
    out, denom = binding.dense_attn_score_thd(
        q=q, k=k, lse=lse, cu_seqlens_q=cu, cu_seqlens_kv=cu, ratio=1, softmax_scale=0.2, max_seqlen_kv=6
    )
    assert out.shape == (8, 6)
    assert denom.shape == (8,)


def test_layer_returns_out_and_denom_of_the_documented_shapes_and_dtypes():
    q, k, lse, cu = packed_inputs()
    result = layer.dense_attn_score_recompute_wrapper(
        q, k, lse, 0.2, ratio=1, cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_kv=4
    )
    assert isinstance(result, dict) and set(result) == {"out", "denom"}
    assert result["out"].shape == (8, 4) and result["out"].dtype == torch.float32
    assert result["denom"].shape == (8,) and result["denom"].dtype == torch.float32


def test_layer_accepts_the_cu_seqlens_k_and_max_seqlen_k_aliases():
    q, k, lse, cu = packed_inputs()
    aliased = layer.dense_attn_score_recompute_wrapper(
        q, k, lse, 0.2, ratio=1, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_k=4
    )
    direct = layer.dense_attn_score_recompute_wrapper(
        q, k, lse, 0.2, ratio=1, cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_kv=4
    )
    assert aliased["out"].shape == direct["out"].shape == (8, 4)
    assert aliased["denom"].shape == direct["denom"].shape == (8,)


def test_q_causal_offsets_extend_the_causal_limit():
    q, k, lse, cu = packed_inputs(dtype=torch.float32)
    offsets = torch.tensor([1, 2], device="cuda", dtype=torch.int32)
    out, _ = binding.dense_attn_score_thd(
        q=q,
        k=k,
        lse=lse,
        cu_seqlens_q=cu,
        cu_seqlens_kv=cu,
        ratio=1,
        softmax_scale=0.1,
        max_seqlen_kv=4,
        q_causal_offsets=offsets,
    )
    lengths = (cu[1:] - cu[:-1]).repeat_interleave(cu[1:] - cu[:-1])
    positions = torch.arange(4, device="cuda", dtype=torch.int32).repeat(2)
    limit = torch.minimum(lengths, offsets.repeat_interleave(cu[1:] - cu[:-1]) + positions + 1)
    visible = torch.arange(4, device="cuda", dtype=torch.int32)[None, :] < limit[:, None]
    assert torch.equal(out.isinf(), ~visible)
    assert torch.isfinite(out[visible]).all()


@pytest.mark.parametrize(
    "types",
    [
        (torch.bfloat16, torch.float32),
        (torch.float32, torch.bfloat16),
        (torch.float16, torch.bfloat16),
    ],
)
def test_layer_accepts_mixed_q_and_k_storage(types):
    q = rand((8, 4, 32), types[0], 615)
    k = rand((8, 1, 32), types[1], 616)
    lse = rand((8, 4), torch.float32, 617)
    cu = torch.tensor([0, 4, 8], device="cuda", dtype=torch.int32)
    result = layer.dense_attn_score_recompute_wrapper(
        q, k, lse, 0.2, ratio=1, cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_kv=4
    )
    assert result["out"].shape == (8, 4)
    assert result["denom"].shape == (8,)


def test_layer_requires_the_whole_thd_metadata():
    q, k, lse, cu = packed_inputs()
    with pytest.raises(ValueError, match="THD mode requires"):
        layer.dense_attn_score_recompute_wrapper(q, k, lse, 0.2, ratio=1, cu_seqlens_q=cu, cu_seqlens_kv=cu)


def test_layer_rejects_offsets_without_the_thd_metadata():
    q, k, lse, _ = packed_inputs()
    offsets = torch.tensor([1, 2], device="cuda", dtype=torch.int32)
    with pytest.raises(ValueError, match="q_causal_offsets requires cu_seqlens_q and cu_seqlens_kv"):
        layer.dense_attn_score_recompute_wrapper(q, k, lse, 0.2, q_causal_offsets=offsets)


def test_layer_rejects_packed_tensors_without_the_thd_metadata():
    q, k, lse, _ = packed_inputs()
    with pytest.raises(RuntimeError, match="q must be"):
        layer.dense_attn_score_recompute_wrapper(q, k, lse, 0.2)


@pytest.mark.parametrize("name", ["q", "k", "lse", "cu_seqlens_q"])
def test_rejects_cpu_tensors(name):
    q, k, lse, cu = packed_inputs()
    arguments = {"q": q, "k": k, "lse": lse, "cu_seqlens_q": cu, "cu_seqlens_kv": cu}
    arguments[name] = arguments[name].cpu()
    with pytest.raises(ValueError, match="cuda device"):
        binding.dense_attn_score_thd(max_seqlen_kv=4, **arguments)


def test_binding_rejects_non_contiguous_tensors():
    q, k, lse, cu = packed_inputs()
    with pytest.raises(ValueError, match="non-contiguous"):
        binding.dense_attn_score_thd(
            q=q.transpose(0, 1), k=k, lse=lse, cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_kv=4
        )


@pytest.mark.parametrize("name", ["cu_seqlens_q", "cu_seqlens_kv"])
def test_rejects_cu_seqlens_of_the_wrong_dtype(name):
    q, k, lse, cu = packed_inputs()
    arguments = {"cu_seqlens_q": cu, "cu_seqlens_kv": cu}
    arguments[name] = cu.to(torch.int64)
    with pytest.raises(RuntimeError, match=f"{name} must be INT32"):
        binding.dense_attn_score_thd(q=q, k=k, lse=lse, max_seqlen_kv=4, **arguments)


def test_rejects_offsets_of_the_wrong_dtype():
    q, k, lse, cu = packed_inputs()
    offsets = torch.tensor([1, 2], device="cuda", dtype=torch.float32)
    with pytest.raises(RuntimeError, match="q_causal_offsets must be INT32"):
        binding.dense_attn_score_thd(
            q=q, k=k, lse=lse, cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_kv=4, q_causal_offsets=offsets
        )


def test_rejects_mismatched_prefix_lengths():
    q, k, lse, cu = packed_inputs()
    short = torch.tensor([0, 8], device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="dimension 0 of cu_seqlens_q must equal dimension 0 of cu_seqlens_kv"):
        binding.dense_attn_score_thd(q=q, k=k, lse=lse, cu_seqlens_q=cu, cu_seqlens_kv=short, max_seqlen_kv=4)


def test_rejects_a_single_entry_prefix():
    q, k, lse, cu = packed_inputs()
    single = torch.tensor([0], device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="cu_seqlens_q must hold at least two entries"):
        binding.dense_attn_score_thd(q=q, k=k, lse=lse, cu_seqlens_q=single, cu_seqlens_kv=single, max_seqlen_kv=4)


def test_rejects_offsets_of_the_wrong_length():
    q, k, lse, cu = packed_inputs()
    offsets = torch.tensor([1], device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="inconsistent dimension"):
        binding.dense_attn_score_thd(
            q=q, k=k, lse=lse, cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_kv=4, q_causal_offsets=offsets
        )


def test_rejects_lse_of_the_wrong_dtype():
    q, k, lse, cu = packed_inputs()
    with pytest.raises(RuntimeError, match="lse must be FP32"):
        binding.dense_attn_score_thd(
            q=q, k=k, lse=lse.to(torch.float16), cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_kv=4
        )


@pytest.mark.parametrize("name", ["q", "k", "lse"])
def test_rejects_wrong_input_ranks(name):
    q, k, lse, cu = packed_inputs()
    broken = {"q": q[None], "k": k[:, 0, :], "lse": lse[None]}
    arguments = {"q": q, "k": k, "lse": lse}
    arguments[name] = broken[name]
    with pytest.raises(RuntimeError, match=f"{name} must be"):
        binding.dense_attn_score_thd(cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_kv=4, **arguments)


def test_rejects_a_key_head_dim_off_q():
    q, k, lse, cu = packed_inputs()
    short_k = rand((8, 1, 32), torch.bfloat16, SEED + 3)
    with pytest.raises(RuntimeError, match="dimension 2 of k must equal dimension 2 of q"):
        binding.dense_attn_score_thd(q=q, k=short_k, lse=lse, cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_kv=4)


@pytest.mark.parametrize("ratio", [0, -4])
def test_rejects_a_non_positive_ratio(ratio):
    q, k, lse, cu = packed_inputs()
    with pytest.raises(RuntimeError, match="ratio must be positive"):
        binding.dense_attn_score_thd(q=q, k=k, lse=lse, cu_seqlens_q=cu, cu_seqlens_kv=cu, ratio=ratio, max_seqlen_kv=4)


@pytest.mark.parametrize("scale", [float("inf"), float("nan")])
def test_rejects_a_non_finite_softmax_scale(scale):
    q, k, lse, cu = packed_inputs()
    with pytest.raises(RuntimeError, match="softmax_scale must be finite"):
        binding.dense_attn_score_thd(
            q=q, k=k, lse=lse, cu_seqlens_q=cu, cu_seqlens_kv=cu, softmax_scale=scale, max_seqlen_kv=4
        )


@pytest.mark.parametrize("bad_dtype", [torch.int32, torch.float64])
def test_rejects_unsupported_input_dtypes(bad_dtype):
    q, k, lse, cu = packed_inputs()
    k = torch.zeros_like(k, dtype=bad_dtype)
    with pytest.raises(RuntimeError, match="does not support"):
        binding.dense_attn_score_thd(q=q, k=k, lse=lse, cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_kv=4)


def test_runs_on_a_non_default_stream():
    q, k, lse, cu = packed_inputs()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        result = layer.dense_attn_score_recompute_wrapper(
            q, k, lse, 0.2, ratio=1, cu_seqlens_q=cu, cu_seqlens_kv=cu, max_seqlen_kv=4
        )
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    assert result["out"].shape == (8, 4)
    assert result["denom"].shape == (8,)
