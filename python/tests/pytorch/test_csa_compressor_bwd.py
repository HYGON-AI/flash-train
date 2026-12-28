# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""API tests of the CSA compressor backward: the csa_compressor_backward_wrapper layer and the flash_train_torch.dsa.csa_compressor_bwd binding."""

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


def test_binding_returns_three_gradients_shaped_like_their_inputs():
    kv, score, ape, cu, cu_comp = compressor_inputs()
    grad = torch.ones((16, 32), device="cuda", dtype=torch.bfloat16)
    grad_kv, grad_score, grad_ape = binding.csa_compressor_bwd(
        kv=kv,
        score=score,
        ape=ape,
        cu_seqlens=cu,
        cu_seqlens_comp=cu_comp,
        grad_compressed=grad,
        ratio=4,
        head_dim=32,
        coff=1,
    )
    assert grad_kv.shape == kv.shape and grad_kv.dtype == torch.bfloat16
    assert grad_score.shape == score.shape and grad_score.dtype == torch.bfloat16
    assert grad_ape.shape == ape.shape and grad_ape.dtype == torch.float32


def test_layer_returns_a_tuple_of_three_gradients():
    kv, score, ape, cu, cu_comp = compressor_inputs()
    grad = torch.ones((16, 32), device="cuda", dtype=torch.bfloat16)
    grads = layer.csa_compressor_backward_wrapper(kv, score, ape, cu, cu_comp, grad, 4, 32, 1)
    assert isinstance(grads, tuple) and len(grads) == 3
    grad_kv, grad_score, grad_ape = grads
    assert grad_kv.shape == kv.shape and grad_kv.dtype == kv.dtype
    assert grad_score.shape == score.shape and grad_score.dtype == score.dtype
    assert grad_ape.shape == ape.shape and grad_ape.dtype == ape.dtype


def test_positions_outside_complete_blocks_receive_no_gradient():
    # Six tokens with one complete block: the leftover tokens 4 and 5 are read by no complete block.
    kv, score, ape, _, _ = compressor_inputs(total_tokens=6, sequences=1)
    cu = torch.tensor([0, 6], device="cuda", dtype=torch.int32)
    cu_comp = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
    grad = torch.ones((1, 32), device="cuda", dtype=torch.bfloat16)
    grad_kv, grad_score, _ = binding.csa_compressor_bwd(
        kv=kv,
        score=score,
        ape=ape,
        cu_seqlens=cu,
        cu_seqlens_comp=cu_comp,
        grad_compressed=grad,
        ratio=4,
        head_dim=32,
        coff=1,
    )
    assert torch.all(grad_kv[:4] != 0)
    assert torch.all(grad_score[:4] != 0)
    assert torch.all(grad_kv[4:] == 0)
    assert torch.all(grad_score[4:] == 0)


def test_an_empty_gradient_zeroes_every_gradient():
    kv, score, ape, cu, _ = compressor_inputs()
    cu_comp = torch.tensor([0, 0, 0], device="cuda", dtype=torch.int32)
    grad = torch.zeros((0, 32), device="cuda", dtype=torch.bfloat16)
    grad_kv, grad_score, grad_ape = binding.csa_compressor_bwd(
        kv=kv,
        score=score,
        ape=ape,
        cu_seqlens=cu,
        cu_seqlens_comp=cu_comp,
        grad_compressed=grad,
        ratio=4,
        head_dim=32,
        coff=1,
    )
    assert torch.all(grad_kv == 0)
    assert torch.all(grad_score == 0)
    assert torch.all(grad_ape == 0)


def test_rejects_a_grad_compressed_that_is_not_bf16():
    kv, score, ape, cu, cu_comp = compressor_inputs()
    grad = torch.ones((16, 32), device="cuda", dtype=torch.float32)
    with pytest.raises(RuntimeError, match="grad_compressed must be BF16"):
        binding.csa_compressor_bwd(
            kv=kv,
            score=score,
            ape=ape,
            cu_seqlens=cu,
            cu_seqlens_comp=cu_comp,
            grad_compressed=grad,
            ratio=4,
            head_dim=32,
            coff=1,
        )


def test_rejects_kv_that_is_not_bf16():
    kv, score, ape, cu, cu_comp = compressor_inputs()
    grad = torch.ones((16, 32), device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="kv must be BF16"):
        binding.csa_compressor_bwd(
            kv=kv.to(torch.float32),
            score=score,
            ape=ape,
            cu_seqlens=cu,
            cu_seqlens_comp=cu_comp,
            grad_compressed=grad,
            ratio=4,
            head_dim=32,
            coff=1,
        )


def test_rejects_ape_that_is_not_fp32():
    kv, score, ape, cu, cu_comp = compressor_inputs()
    grad = torch.ones((16, 32), device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="ape must be FP32"):
        binding.csa_compressor_bwd(
            kv=kv,
            score=score,
            ape=ape.to(torch.bfloat16),
            cu_seqlens=cu,
            cu_seqlens_comp=cu_comp,
            grad_compressed=grad,
            ratio=4,
            head_dim=32,
            coff=1,
        )


@pytest.mark.parametrize("ratio", [0, -4])
def test_rejects_a_non_positive_ratio(ratio):
    kv, score, ape, cu, cu_comp = compressor_inputs()
    grad = torch.ones((16, 32), device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="ratio must be positive"):
        binding.csa_compressor_bwd(
            kv=kv,
            score=score,
            ape=ape,
            cu_seqlens=cu,
            cu_seqlens_comp=cu_comp,
            grad_compressed=grad,
            ratio=ratio,
            head_dim=32,
            coff=1,
        )


def test_rejects_a_non_positive_coff():
    kv, score, ape, cu, cu_comp = compressor_inputs()
    grad = torch.ones((16, 32), device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="coff must be positive"):
        binding.csa_compressor_bwd(
            kv=kv,
            score=score,
            ape=ape,
            cu_seqlens=cu,
            cu_seqlens_comp=cu_comp,
            grad_compressed=grad,
            ratio=4,
            head_dim=32,
            coff=0,
        )


def test_rejects_a_non_positive_head_dim():
    kv, score, ape, cu, cu_comp = compressor_inputs()
    grad = torch.ones((16, 32), device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="head_dim must be positive"):
        binding.csa_compressor_bwd(
            kv=kv,
            score=score,
            ape=ape,
            cu_seqlens=cu,
            cu_seqlens_comp=cu_comp,
            grad_compressed=grad,
            ratio=4,
            head_dim=0,
            coff=1,
        )


def test_rejects_a_kv_width_off_the_head_dim_and_coff():
    kv, score, ape, cu, cu_comp = compressor_inputs()
    narrow_kv = kv[:, :16].contiguous()
    narrow_grad = torch.ones((16, 16), device="cuda", dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="kv has an inconsistent dimension"):
        binding.csa_compressor_bwd(
            kv=narrow_kv,
            score=narrow_kv,
            ape=ape,
            cu_seqlens=cu,
            cu_seqlens_comp=cu_comp,
            grad_compressed=narrow_grad,
            ratio=4,
            head_dim=32,
            coff=1,
        )


def test_rejects_a_score_of_a_shape_off_kv():
    kv, score, ape, cu, cu_comp = compressor_inputs()
    grad = torch.ones((16, 32), device="cuda", dtype=torch.bfloat16)
    narrow_score = score[:, :16].contiguous()
    with pytest.raises(RuntimeError, match="score must have kv's shape"):
        binding.csa_compressor_bwd(
            kv=kv,
            score=narrow_score,
            ape=ape,
            cu_seqlens=cu,
            cu_seqlens_comp=cu_comp,
            grad_compressed=grad,
            ratio=4,
            head_dim=32,
            coff=1,
        )


def test_rejects_an_ape_with_the_wrong_ratio_rows():
    kv, score, ape, cu, cu_comp = compressor_inputs()
    grad = torch.ones((16, 32), device="cuda", dtype=torch.bfloat16)
    short_ape = ape[:-1].contiguous()
    with pytest.raises(RuntimeError, match="dimension 0 of ape must be ratio"):
        binding.csa_compressor_bwd(
            kv=kv,
            score=score,
            ape=short_ape,
            cu_seqlens=cu,
            cu_seqlens_comp=cu_comp,
            grad_compressed=grad,
            ratio=4,
            head_dim=32,
            coff=1,
        )


@pytest.mark.parametrize("name", ["cu_seqlens", "cu_seqlens_comp"])
def test_rejects_cu_seqlens_of_the_wrong_dtype(name):
    kv, score, ape, cu, cu_comp = compressor_inputs()
    grad = torch.ones((16, 32), device="cuda", dtype=torch.bfloat16)
    arguments = {"cu_seqlens": cu, "cu_seqlens_comp": cu_comp}
    arguments[name] = arguments[name].to(torch.int64)
    with pytest.raises(RuntimeError, match=f"{name} must be INT32"):
        binding.csa_compressor_bwd(
            kv=kv, score=score, ape=ape, grad_compressed=grad, ratio=4, head_dim=32, coff=1, **arguments
        )


def test_rejects_mismatched_prefix_lengths():
    kv, score, ape, cu, _ = compressor_inputs()
    grad = torch.ones((16, 32), device="cuda", dtype=torch.bfloat16)
    one_sequence = torch.tensor([0, 32], device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="dimension 0 of cu_seqlens must equal dimension 0 of cu_seqlens_comp"):
        binding.csa_compressor_bwd(
            kv=kv,
            score=score,
            ape=ape,
            cu_seqlens=cu,
            cu_seqlens_comp=one_sequence,
            grad_compressed=grad,
            ratio=4,
            head_dim=32,
            coff=1,
        )


@pytest.mark.parametrize("name", ["kv", "score", "ape", "cu_seqlens"])
def test_rejects_cpu_tensors(name):
    kv, score, ape, cu, cu_comp = compressor_inputs()
    grad = torch.ones((16, 32), device="cuda", dtype=torch.bfloat16)
    arguments = {"kv": kv, "score": score, "ape": ape, "cu_seqlens": cu, "cu_seqlens_comp": cu_comp}
    arguments[name] = arguments[name].cpu()
    with pytest.raises(ValueError, match="cuda device"):
        binding.csa_compressor_bwd(grad_compressed=grad, ratio=4, head_dim=32, coff=1, **arguments)


def test_binding_rejects_non_contiguous_tensors():
    kv, score, ape, cu, cu_comp = compressor_inputs()
    grad = torch.ones((16, 32), device="cuda", dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="non-contiguous"):
        binding.csa_compressor_bwd(
            kv=kv.t(),
            score=score,
            ape=ape,
            cu_seqlens=cu,
            cu_seqlens_comp=cu_comp,
            grad_compressed=grad,
            ratio=4,
            head_dim=32,
            coff=1,
        )


def test_layer_accepts_non_contiguous_inputs():
    wide = rand((64, 64), torch.bfloat16, SEED)
    kv = wide[:, :32]
    score = wide[:, 32:].contiguous()
    ape = rand((4, 32), torch.float32, SEED + 2)
    cu = torch.tensor([0, 32, 64], device="cuda", dtype=torch.int32)
    cu_comp = torch.tensor([0, 8, 16], device="cuda", dtype=torch.int32)
    grad = torch.ones((16, 32), device="cuda", dtype=torch.bfloat16)
    assert not kv.is_contiguous()
    grad_kv, grad_score, grad_ape = layer.csa_compressor_backward_wrapper(kv, score, ape, cu, cu_comp, grad, 4, 32, 1)
    assert grad_kv.shape == kv.shape
    assert grad_score.shape == score.shape
    assert grad_ape.shape == ape.shape


def test_runs_on_a_non_default_stream():
    kv, score, ape, cu, cu_comp = compressor_inputs()
    grad = torch.ones((16, 32), device="cuda", dtype=torch.bfloat16)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        grads = layer.csa_compressor_backward_wrapper(kv, score, ape, cu, cu_comp, grad, 4, 32, 1)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    assert grads[0].shape == kv.shape
    assert grads[2].dtype == torch.float32
