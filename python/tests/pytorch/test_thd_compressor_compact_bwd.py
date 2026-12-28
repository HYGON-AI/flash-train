# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""API behaviour of the THD compressor input compaction backward.

Covers the layer's ``run_compressor_input_compact_bwd`` and the binding's
``compressor_input_compact_backward``: the two caller-owned gradient buffers (zeroed outside
the gathered rows), the halo scatter, non-contiguous sources through the layer, and the
rejected inputs.
"""

import pytest
import torch

import flash_train.flash_train_torch.dsa as dsa_binding
import flash_train.pytorch.dsa as dsa_layer

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="no visible HCU device")


def _rand(*shape, dtype=torch.float32, seed=0):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(*shape, device="cuda", generator=generator).to(dtype)


def test_layer_scatters_into_zeroed_buffers():
    """Five sequences, three visible groups."""
    cu_values = [0, 0, 3, 11, 11, 17]
    l_local, row_width, capacity, ratio, d_comp, halo_rows = 6, 5, 5, 2, 1, 3
    grad_compact = torch.arange(1, 1 + capacity * ratio * row_width, dtype=torch.float32)
    grad_compact = grad_compact.reshape(capacity * ratio, row_width).cuda()
    grad_hidden = torch.full((l_local, row_width), -99.0, device="cuda")
    grad_halo = torch.full((halo_rows, row_width), -99.0, device="cuda")
    cu = torch.tensor(cu_values, device="cuda", dtype=torch.int32)
    dsa_layer.run_compressor_input_compact_bwd(grad_compact, grad_hidden, grad_halo, cu, 6, ratio, d_comp)
    expected_hidden = torch.zeros((l_local, row_width))
    expected_halo = torch.zeros((halo_rows, row_width))
    expected_hidden[:5] = grad_compact[1:6].cpu()
    expected_halo[-1] = grad_compact[0].cpu()
    assert torch.equal(grad_hidden.cpu(), expected_hidden)
    assert torch.equal(grad_halo.cpu(), expected_halo)


def test_layer_identity_scatter_with_no_halo():
    """One sequence covering the rank exactly: the local gradient is the compact gradient."""
    l_local, ratio, capacity, row_width = 4, 2, 2, 5
    grad_compact = _rand(capacity * ratio, row_width, seed=41)
    grad_hidden = torch.zeros((l_local, row_width), device="cuda")
    grad_halo = torch.zeros((0, row_width), device="cuda")
    cu = torch.tensor([0, 4], device="cuda", dtype=torch.int32)
    dsa_layer.run_compressor_input_compact_bwd(grad_compact, grad_hidden, grad_halo, cu, 0, ratio, 0)
    assert torch.equal(grad_hidden, grad_compact)
    assert torch.count_nonzero(grad_halo) == 0


def test_layer_accepts_a_strided_gradient_source():
    l_local, ratio, capacity, row_width = 4, 2, 2, 5
    storage = _rand(capacity * ratio, 3, row_width, seed=43)
    grad_compact = storage[:, 1, :]
    assert not grad_compact.is_contiguous()
    grad_hidden = torch.zeros((l_local, row_width), device="cuda")
    grad_halo = torch.zeros((0, row_width), device="cuda")
    cu = torch.tensor([0, 4], device="cuda", dtype=torch.int32)
    dsa_layer.run_compressor_input_compact_bwd(grad_compact, grad_hidden, grad_halo, cu, 0, ratio, 0)
    assert torch.equal(grad_hidden, grad_compact.contiguous())


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_layer_accepts_every_supported_dtype(dtype):
    l_local, ratio, capacity, row_width = 4, 2, 2, 5
    grad_compact = _rand(capacity * ratio, row_width, dtype=dtype, seed=45)
    grad_hidden = torch.zeros((l_local, row_width), device="cuda", dtype=dtype)
    grad_halo = torch.zeros((0, row_width), device="cuda", dtype=dtype)
    cu = torch.tensor([0, 4], device="cuda", dtype=torch.int32)
    dsa_layer.run_compressor_input_compact_bwd(grad_compact, grad_hidden, grad_halo, cu, 0, ratio, 0)
    assert torch.equal(grad_hidden, grad_compact)


def test_layer_runs_on_a_non_default_stream():
    l_local, ratio, capacity, row_width = 4, 2, 2, 5
    grad_compact = _rand(capacity * ratio, row_width, seed=47)
    grad_hidden = torch.zeros((l_local, row_width), device="cuda")
    grad_halo = torch.zeros((0, row_width), device="cuda")
    cu = torch.tensor([0, 4], device="cuda", dtype=torch.int32)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        dsa_layer.run_compressor_input_compact_bwd(grad_compact, grad_hidden, grad_halo, cu, 0, ratio, 0)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    assert torch.equal(grad_hidden, grad_compact)


def test_binding_takes_positional_arguments_only():
    cu = torch.tensor([0, 4], device="cuda", dtype=torch.int32)
    with pytest.raises(TypeError):
        dsa_binding.compressor_input_compact_backward(
            grad_hidden_compact=torch.zeros(4, 5, device="cuda"),
            cu_seqlens=cu,
            grad_hidden_local=torch.zeros(4, 5, device="cuda"),
            grad_boundary_hidden=torch.zeros(0, 5, device="cuda"),
            global_start=0,
            ratio=2,
            d_comp=0,
        )


def test_binding_rejects_a_cpu_tensor():
    cu = torch.tensor([0, 4], device="cuda", dtype=torch.int32)
    with pytest.raises(
        ValueError, match="compressor_input_compact_backward: grad_hidden_compact must be a tensor on a cuda device"
    ):
        dsa_binding.compressor_input_compact_backward(
            torch.zeros(4, 5),
            cu,
            torch.zeros(4, 5, device="cuda"),
            torch.zeros(0, 5, device="cuda"),
            0,
            2,
            0,
        )


def test_binding_rejects_a_non_contiguous_gradient():
    cu = torch.tensor([0, 4], device="cuda", dtype=torch.int32)
    grad_compact = torch.zeros(4, 3, 5, device="cuda")[:, 1, :]
    assert not grad_compact.is_contiguous()
    with pytest.raises(ValueError, match="non-contiguous"):
        dsa_binding.compressor_input_compact_backward(
            grad_compact,
            cu,
            torch.zeros(4, 5, device="cuda"),
            torch.zeros(0, 5, device="cuda"),
            0,
            2,
            0,
        )


def test_binding_rejects_unsupported_gradient_dtypes():
    # The grad_hidden check runs before the grad_compact dtype check, so FP64 everywhere is
    # reported against grad_hidden.
    cu = torch.tensor([0, 4], device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="grad_hidden must have grad_compact's rank, dimensions but the first"):
        dsa_binding.compressor_input_compact_backward(
            torch.zeros(4, 5, device="cuda", dtype=torch.float64),
            cu,
            torch.zeros(4, 5, device="cuda", dtype=torch.float64),
            torch.zeros(0, 5, device="cuda", dtype=torch.float64),
            0,
            2,
            0,
        )


def test_binding_rejects_a_grad_hidden_off_the_trailing_shape():
    cu = torch.tensor([0, 4], device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="grad_hidden must have grad_compact's rank, dimensions but the first"):
        dsa_binding.compressor_input_compact_backward(
            torch.zeros(4, 5, device="cuda"),
            cu,
            torch.zeros(4, 6, device="cuda"),
            torch.zeros(0, 5, device="cuda"),
            0,
            2,
            0,
        )


def test_binding_rejects_a_grad_halo_off_the_dtype():
    cu = torch.tensor([0, 4], device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="grad_halo must have grad_compact's rank, dimensions but the first"):
        dsa_binding.compressor_input_compact_backward(
            torch.zeros(4, 5, device="cuda"),
            cu,
            torch.zeros(4, 5, device="cuda"),
            torch.zeros(1, 5, device="cuda", dtype=torch.float16),
            0,
            2,
            0,
        )


def test_binding_rejects_overlapping_gradient_buffers():
    cu = torch.tensor([0, 4], device="cuda", dtype=torch.int32)
    storage = torch.zeros(12, 5, device="cuda")
    grad_hidden = storage[:4]
    grad_halo = storage[2:4]
    overlap_begin = max(grad_hidden.data_ptr(), grad_halo.data_ptr())
    overlap_end = min(
        grad_hidden.data_ptr() + grad_hidden.numel() * grad_hidden.element_size(),
        grad_halo.data_ptr() + grad_halo.numel() * grad_halo.element_size(),
    )
    assert overlap_begin < overlap_end
    with pytest.raises(RuntimeError, match="overlaps"):
        dsa_binding.compressor_input_compact_backward(
            torch.zeros(4, 5, device="cuda"),
            cu,
            grad_hidden,
            grad_halo,
            0,
            2,
            0,
        )


def test_binding_rejects_an_int64_cu_seqlens():
    cu = torch.tensor([0, 4], device="cuda", dtype=torch.int64)
    with pytest.raises(RuntimeError, match="cu_seqlens must be rank 1 in INT32"):
        dsa_binding.compressor_input_compact_backward(
            torch.zeros(4, 5, device="cuda"),
            cu,
            torch.zeros(4, 5, device="cuda"),
            torch.zeros(0, 5, device="cuda"),
            0,
            2,
            0,
        )


@pytest.mark.parametrize("ratio,d_comp", [(0, 0), (2, 2)])
def test_binding_rejects_an_invalid_compressor_geometry(ratio, d_comp):
    cu = torch.tensor([0, 4], device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="invalid THD compressor geometry"):
        dsa_binding.compressor_input_compact_backward(
            torch.zeros(4, 5, device="cuda"),
            cu,
            torch.zeros(4, 5, device="cuda"),
            torch.zeros(1, 5, device="cuda"),
            0,
            ratio,
            d_comp,
        )
