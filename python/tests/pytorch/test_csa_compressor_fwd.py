# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""API tests of the CSA compressor forward: the csa_compressor_forward_wrapper layer and the flash_train_torch.dsa.csa_compressor_fwd binding."""

import pytest
import torch

import flash_train.pytorch.dsa as layer
from flash_train.flash_train_torch import dsa as binding

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="no visible HCU device")

SEED = 31


def rand(shape, dtype, seed=SEED):
    generator = torch.Generator(device="cuda")
    generator.manual_seed(seed)
    return torch.randn(*shape, device="cuda", dtype=dtype, generator=generator)


def compressor_inputs(total_tokens=64, head_dim=32, ratio=4, coff=1, sequences=2, seed=SEED):
    width = coff * head_dim
    kv = rand((total_tokens, width), torch.bfloat16, seed)
    score = rand((total_tokens, width), torch.bfloat16, seed + 1)
    ape = rand((ratio, width), torch.float32, seed + 2)
    per_sequence = total_tokens // sequences
    cu_seqlens = torch.arange(0, total_tokens + 1, per_sequence, device="cuda", dtype=torch.int32)
    cu_seqlens_comp = torch.arange(
        0, total_tokens // ratio + 1, per_sequence // ratio, device="cuda", dtype=torch.int32
    )
    return kv, score, ape, cu_seqlens, cu_seqlens_comp


def test_binding_returns_a_compressed_tensor_of_the_documented_shape_and_dtype():
    kv, score, ape, cu, cu_comp = compressor_inputs()
    out = binding.csa_compressor_fwd(
        kv=kv, score=score, ape=ape, cu_seqlens=cu, cu_seqlens_comp=cu_comp, ratio=4, head_dim=32, coff=1, total_comp=16
    )
    assert out.shape == (16, 32)
    assert out.dtype == torch.bfloat16
    assert out.device.type == "cuda"


def test_layer_returns_the_out_entry_of_the_documented_shape_and_dtype():
    kv, score, ape, cu, cu_comp = compressor_inputs()
    result = layer.csa_compressor_forward_wrapper(kv, score, ape, cu, cu_comp, 4, 32, 1, 16)
    assert isinstance(result, dict) and set(result) == {"out"}
    assert result["out"].shape == (16, 32)
    assert result["out"].dtype == torch.bfloat16


def test_coff_two_reads_the_previous_block_from_a_doubled_width():
    kv, score, ape, cu, cu_comp = compressor_inputs(head_dim=32, coff=2)
    # kv and score carry the previous block's columns ahead of the block's own; ape gains the previous block's rows.
    out = binding.csa_compressor_fwd(
        kv=kv, score=score, ape=ape, cu_seqlens=cu, cu_seqlens_comp=cu_comp, ratio=4, head_dim=32, coff=2, total_comp=16
    )
    assert out.shape == (16, 32)
    assert out.dtype == torch.bfloat16


def test_an_empty_output_is_allowed():
    kv, score, ape, cu, cu_comp = compressor_inputs(sequences=1)
    out = binding.csa_compressor_fwd(
        kv=kv, score=score, ape=ape, cu_seqlens=cu, cu_seqlens_comp=cu_comp, ratio=4, head_dim=32, coff=1, total_comp=0
    )
    assert out.shape == (0, 32)
    assert out.dtype == torch.bfloat16


def test_a_block_without_its_full_window_is_zero():
    # Six tokens with two declared compressed slots: the second block's window is incomplete, and a segment whose
    # declared block count does not match its complete blocks compresses to zero, the incomplete block included.
    kv, score, ape, _, _ = compressor_inputs(total_tokens=6, sequences=1)
    cu = torch.tensor([0, 6], device="cuda", dtype=torch.int32)
    cu_comp = torch.tensor([0, 2], device="cuda", dtype=torch.int32)
    out = binding.csa_compressor_fwd(
        kv=kv, score=score, ape=ape, cu_seqlens=cu, cu_seqlens_comp=cu_comp, ratio=4, head_dim=32, coff=1, total_comp=2
    )
    assert out.shape == (2, 32)
    assert torch.all(out == 0)


def test_rejects_kv_that_is_not_bf16():
    kv, score, ape, cu, cu_comp = compressor_inputs()
    with pytest.raises(RuntimeError, match="kv must be BF16"):
        binding.csa_compressor_fwd(
            kv=kv.to(torch.float32),
            score=score,
            ape=ape,
            cu_seqlens=cu,
            cu_seqlens_comp=cu_comp,
            ratio=4,
            head_dim=32,
            coff=1,
            total_comp=16,
        )


def test_rejects_score_that_is_not_bf16():
    kv, score, ape, cu, cu_comp = compressor_inputs()
    with pytest.raises(RuntimeError, match="score must be BF16"):
        binding.csa_compressor_fwd(
            kv=kv,
            score=score.to(torch.float16),
            ape=ape,
            cu_seqlens=cu,
            cu_seqlens_comp=cu_comp,
            ratio=4,
            head_dim=32,
            coff=1,
            total_comp=16,
        )


def test_rejects_ape_that_is_not_fp32():
    kv, score, ape, cu, cu_comp = compressor_inputs()
    with pytest.raises(RuntimeError, match="ape must be FP32"):
        binding.csa_compressor_fwd(
            kv=kv,
            score=score,
            ape=ape.to(torch.bfloat16),
            cu_seqlens=cu,
            cu_seqlens_comp=cu_comp,
            ratio=4,
            head_dim=32,
            coff=1,
            total_comp=16,
        )


@pytest.mark.parametrize("ratio", [0, -4])
def test_rejects_a_non_positive_ratio(ratio):
    kv, score, ape, cu, cu_comp = compressor_inputs()
    with pytest.raises(RuntimeError, match="ratio must be positive"):
        binding.csa_compressor_fwd(
            kv=kv,
            score=score,
            ape=ape,
            cu_seqlens=cu,
            cu_seqlens_comp=cu_comp,
            ratio=ratio,
            head_dim=32,
            coff=1,
            total_comp=16,
        )


def test_rejects_a_non_positive_coff():
    kv, score, ape, cu, cu_comp = compressor_inputs()
    with pytest.raises(RuntimeError, match="coff must be positive"):
        binding.csa_compressor_fwd(
            kv=kv,
            score=score,
            ape=ape,
            cu_seqlens=cu,
            cu_seqlens_comp=cu_comp,
            ratio=4,
            head_dim=32,
            coff=0,
            total_comp=16,
        )


def test_rejects_a_non_positive_head_dim():
    kv, score, ape, cu, cu_comp = compressor_inputs()
    with pytest.raises(RuntimeError, match="head_dim must be positive"):
        binding.csa_compressor_fwd(
            kv=kv,
            score=score,
            ape=ape,
            cu_seqlens=cu,
            cu_seqlens_comp=cu_comp,
            ratio=4,
            head_dim=0,
            coff=1,
            total_comp=16,
        )


def test_rejects_a_kv_width_off_the_head_dim_and_coff():
    kv, score, ape, cu, cu_comp = compressor_inputs()
    narrow_kv = kv[:, :16].contiguous()
    with pytest.raises(RuntimeError, match="kv has an inconsistent dimension"):
        binding.csa_compressor_fwd(
            kv=narrow_kv,
            score=narrow_kv,
            ape=ape,
            cu_seqlens=cu,
            cu_seqlens_comp=cu_comp,
            ratio=4,
            head_dim=32,
            coff=1,
            total_comp=16,
        )


def test_rejects_a_score_of_a_shape_off_kv():
    kv, score, ape, cu, cu_comp = compressor_inputs()
    narrow_score = score[:, :16].contiguous()
    with pytest.raises(RuntimeError, match="score must have kv's shape"):
        binding.csa_compressor_fwd(
            kv=kv,
            score=narrow_score,
            ape=ape,
            cu_seqlens=cu,
            cu_seqlens_comp=cu_comp,
            ratio=4,
            head_dim=32,
            coff=1,
            total_comp=16,
        )


def test_rejects_an_ape_with_the_wrong_ratio_rows():
    kv, score, ape, cu, cu_comp = compressor_inputs()
    short_ape = ape[:-1].contiguous()
    with pytest.raises(RuntimeError, match="dimension 0 of ape must be ratio"):
        binding.csa_compressor_fwd(
            kv=kv,
            score=score,
            ape=short_ape,
            cu_seqlens=cu,
            cu_seqlens_comp=cu_comp,
            ratio=4,
            head_dim=32,
            coff=1,
            total_comp=16,
        )


def test_rejects_an_ape_of_the_wrong_width():
    kv, score, ape, cu, cu_comp = compressor_inputs()
    narrow_ape = ape[:, :16].contiguous()
    with pytest.raises(RuntimeError, match="ape has an inconsistent dimension"):
        binding.csa_compressor_fwd(
            kv=kv,
            score=score,
            ape=narrow_ape,
            cu_seqlens=cu,
            cu_seqlens_comp=cu_comp,
            ratio=4,
            head_dim=32,
            coff=1,
            total_comp=16,
        )


@pytest.mark.parametrize("name", ["cu_seqlens", "cu_seqlens_comp"])
def test_rejects_cu_seqlens_of_the_wrong_dtype(name):
    kv, score, ape, cu, cu_comp = compressor_inputs()
    arguments = {"cu_seqlens": cu, "cu_seqlens_comp": cu_comp}
    arguments[name] = arguments[name].to(torch.int64)
    with pytest.raises(RuntimeError, match=f"{name} must be INT32"):
        binding.csa_compressor_fwd(
            kv=kv, score=score, ape=ape, ratio=4, head_dim=32, coff=1, total_comp=16, **arguments
        )


def test_rejects_mismatched_prefix_lengths():
    kv, score, ape, cu, _ = compressor_inputs()
    one_sequence = torch.tensor([0, 32], device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="dimension 0 of cu_seqlens must equal dimension 0 of cu_seqlens_comp"):
        binding.csa_compressor_fwd(
            kv=kv,
            score=score,
            ape=ape,
            cu_seqlens=cu,
            cu_seqlens_comp=one_sequence,
            ratio=4,
            head_dim=32,
            coff=1,
            total_comp=16,
        )


@pytest.mark.parametrize("name", ["kv", "score", "ape", "cu_seqlens"])
def test_rejects_cpu_tensors(name):
    kv, score, ape, cu, cu_comp = compressor_inputs()
    arguments = {"kv": kv, "score": score, "ape": ape, "cu_seqlens": cu, "cu_seqlens_comp": cu_comp}
    arguments[name] = arguments[name].cpu()
    with pytest.raises(ValueError, match="cuda device"):
        binding.csa_compressor_fwd(ratio=4, head_dim=32, coff=1, total_comp=16, **arguments)


def test_binding_rejects_non_contiguous_tensors():
    kv, score, ape, cu, cu_comp = compressor_inputs()
    with pytest.raises(ValueError, match="non-contiguous"):
        binding.csa_compressor_fwd(
            kv=kv.t(),
            score=score,
            ape=ape,
            cu_seqlens=cu,
            cu_seqlens_comp=cu_comp,
            ratio=4,
            head_dim=32,
            coff=1,
            total_comp=16,
        )


def test_layer_accepts_non_contiguous_inputs():
    wide = rand((64, 64), torch.bfloat16, SEED)
    kv = wide[:, :32]
    score = wide[:, 32:].contiguous()
    ape = rand((4, 32), torch.float32, SEED + 2)
    cu = torch.tensor([0, 32, 64], device="cuda", dtype=torch.int32)
    cu_comp = torch.tensor([0, 8, 16], device="cuda", dtype=torch.int32)
    assert not kv.is_contiguous()
    result = layer.csa_compressor_forward_wrapper(kv, score, ape, cu, cu_comp, 4, 32, 1, 16)
    assert result["out"].shape == (16, 32)


def test_runs_on_a_non_default_stream():
    kv, score, ape, cu, cu_comp = compressor_inputs()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        result = layer.csa_compressor_forward_wrapper(kv, score, ape, cu, cu_comp, 4, 32, 1, 16)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    assert result["out"].shape == (16, 32)
    assert result["out"].dtype == torch.bfloat16
