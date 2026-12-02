# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import flash_train.torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="no visible HCU device"
)

# Include a non-power-of-two row count; reductions stay within launcher coverage.
DTYPES = [torch.float32, torch.float16, torch.bfloat16]
# FP32 reduction error plus low-precision storage rounding; absolute error
# also covers near-zero outputs/gradients for inputs bounded to [-0.1, 0.1].
TOLERANCES = {
    torch.float32: (2e-4, 2e-5),
    torch.float16: (2e-2, 2e-3),
    torch.bfloat16: (5e-2, 5e-3),
}

SHAPE_GRID = [(1, 8, 32), (7, 16, 64), (33, 24, 128), (33, 7, 512), (33, 8, 512), (7, 20, 65)]


@pytest.mark.parametrize("shape", SHAPE_GRID)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("weight_dtype", DTYPES)
@pytest.mark.parametrize("offset", [0, 1])
def test_matches_torch(shape, dtype, weight_dtype, offset):
    rows, outputs, reduction = shape
    generator = torch.Generator(device="cuda").manual_seed(7)
    x = (
        torch.rand((rows, reduction), device="cuda", generator=generator) * 0.2 - 0.1
    ).to(dtype)
    weight = (
        torch.rand((outputs, reduction), device="cuda", generator=generator) * 0.2 - 0.1
    ).to(weight_dtype)
    if offset:
        # Contiguous views can have naturally aligned, non-vector-aligned storage.
        # The same shape is also tested aligned, exercising distinct cache keys.
        shifted_x = torch.empty(x.numel() + 1, device="cuda", dtype=dtype)[1:].view_as(x)
        shifted_weight = torch.empty(
            weight.numel() + 1, device="cuda", dtype=weight_dtype
        )[1:].view_as(weight)
        shifted_x.copy_(x)
        shifted_weight.copy_(weight)
        x, weight = shifted_x, shifted_weight
    rx = x.detach().float().requires_grad_()
    rw = weight.detach().float().requires_grad_()
    expected_proj = rx @ rw.T
    expected_r = 1 / (rx.square().mean(-1, keepdim=True).sqrt() + 1e-6)
    grad_proj = (
        torch.rand(expected_proj.shape, device="cuda", generator=generator) * 0.2 - 0.1
    ).to(dtype)
    grad_r = (
        torch.rand(expected_r.shape, device="cuda", generator=generator) * 0.02 - 0.01
    ).to(dtype)
    expected_x, expected_weight = torch.autograd.grad(
        (expected_proj, expected_r), (rx, rw), (grad_proj.float(), grad_r.float())
    )
    actual_x, actual_weight = flash_train.torch.proj_rms_bwd(
        grad_proj, grad_r, x, weight, expected_r.detach().to(dtype)
    )
    rtol, atol = TOLERANCES[dtype]
    assert torch.any(
        expected_x.abs() > atol + rtol * expected_x.abs()
    ), "reference cannot reject all-zero output"
    torch.testing.assert_close(actual_x, expected_x.to(dtype), rtol=rtol, atol=atol)
    rtol, atol = TOLERANCES[weight_dtype]
    assert torch.any(
        expected_weight.abs() > atol + rtol * expected_weight.abs()
    ), "reference cannot reject all-zero output"
    torch.testing.assert_close(
        actual_weight, expected_weight.to(weight_dtype), rtol=rtol, atol=atol
    )


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("weight_dtype", DTYPES)
@pytest.mark.parametrize("output_index", [0, 1])
def test_autograd_wrapper_with_unused_output(dtype, weight_dtype, output_index):
    torch.manual_seed(824)
    x = (torch.randn(7, 64, device="cuda") * 0.1).to(dtype).requires_grad_()
    weight = (torch.randn(8, 64, device="cuda") * 0.1).to(weight_dtype).requires_grad_()
    rx, rw = [v.detach().float().requires_grad_() for v in (x, weight)]
    expected = (rx @ rw.T, 1 / (rx.square().mean(-1, keepdim=True).sqrt() + 1e-6))
    actual = flash_train.torch.fused_proj_rms(x, weight)
    grad = torch.randn_like(actual[output_index]) * 0.01
    actual_grads = torch.autograd.grad(actual[output_index], (x, weight), grad)
    expected_grads = torch.autograd.grad(
        expected[output_index], (rx, rw), grad.float(), allow_unused=True
    )
    rtol = max(TOLERANCES[dtype][0], TOLERANCES[weight_dtype][0])
    atol = max(TOLERANCES[dtype][1], TOLERANCES[weight_dtype][1])
    for value, reference, operand in zip(actual_grads, expected_grads, (x, weight)):
        assert value.dtype == operand.dtype
        if reference is None:
            reference = torch.zeros_like(operand)
        torch.testing.assert_close(value, reference.to(value.dtype), rtol=rtol, atol=atol)
