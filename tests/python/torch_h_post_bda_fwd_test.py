# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import flash_train.torch

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="no visible HCU device"
)

DTYPE = torch.bfloat16


def test_empty_forward_is_noop_and_backward_rejects_nonempty_bias_gradient():
    residual = torch.empty(0, 1, 4, 16, device="cuda")
    h_res = torch.empty(0, 1, 4, 4, device="cuda")
    h_post = torch.empty(0, 1, 4, device="cuda")
    x = torch.empty(0, 1, 16, device="cuda")
    bias = torch.ones(16, device="cuda")
    output = flash_train.torch.h_post_bda_fwd(h_res, residual, h_post, x, bias)
    torch.cuda.synchronize()
    assert output.shape == residual.shape
    with pytest.raises(RuntimeError, match="failed with status"):
        flash_train.torch.h_post_bda_bwd(output, residual, x, h_res, h_post, bias)


def test_zero_channels_forward_is_noop_and_backward_is_unsupported():
    residual = torch.empty(2, 1, 4, 0, device="cuda")
    h_res = torch.ones(2, 1, 4, 4, device="cuda")
    h_post = torch.ones(2, 1, 4, device="cuda")
    x = torch.empty(2, 1, 0, device="cuda")
    output = flash_train.torch.h_post_bda_fwd(h_res, residual, h_post, x)
    torch.cuda.synchronize()
    assert output.shape == residual.shape
    with pytest.raises(RuntimeError, match="failed with status"):
        flash_train.torch.h_post_bda_bwd(output, residual, x, h_res, h_post)


# Include a non-power-of-two row count; reductions stay within launcher coverage.
DTYPES = [torch.float32, torch.float16, torch.bfloat16]
# FP32 reduction error plus low-precision storage rounding; absolute error
# also covers near-zero outputs/gradients for inputs bounded to [-0.1, 0.1].
TOLERANCES = {
    torch.float32: (2e-4, 2e-5),
    torch.float16: (2e-2, 2e-3),
    torch.bfloat16: (5e-2, 5e-3),
}

SHAPE_GRID = [
    (1, 2, 16),
    (7, 4, 32),
    (33, 4, 64),
    (3, 8, 17),
    (257, 4, 40),
    (3, 16, 32),
]


@pytest.mark.parametrize("rows,channels", [(190, 1020), (191, 1012), (192, 1020), (193, 1020),
                                           (254, 516), (255, 772), (256, 516), (257, 516),
                                           (511, 1020), (512, 1020), (513, 516), (1024, 1020), (1024, 1028)])
@pytest.mark.parametrize("has_bias", [False, True])
def test_fp32_eight_stream_width_boundaries(rows, channels, has_bias):
    generator = torch.Generator(device="cuda").manual_seed(31)
    residual = torch.randn((rows, 1, 8, channels), device="cuda", generator=generator)
    h_res = torch.randn((rows, 1, 8, 8), device="cuda", generator=generator)
    h_post = torch.randn((rows, 1, 8), device="cuda", generator=generator)
    x = torch.randn((rows, 1, channels), device="cuda", generator=generator)
    bias = torch.randn(channels, device="cuda", generator=generator) if has_bias else None
    layer = x + bias if has_bias else x
    expected = torch.einsum("...ij,...ic->...jc", h_res, residual) + h_post.unsqueeze(-1) * layer.unsqueeze(-2)
    actual = flash_train.torch.h_post_bda_fwd(h_res, residual, h_post, x, bias)
    torch.testing.assert_close(actual, expected, rtol=2e-4, atol=2e-5)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = flash_train.torch.h_post_bda_fwd(h_res, residual, h_post, x, bias)
    for _ in range(3):
        graph.replay()
        assert torch.equal(captured.view(torch.uint8), actual.view(torch.uint8))


@pytest.mark.parametrize("shape", SHAPE_GRID)
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("mapping_fp32", [False, True])
def test_matches_torch(shape, dtype, mapping_fp32):
    rows, streams, channels = shape
    generator = torch.Generator(device="cuda").manual_seed(7)
    residual = (
        torch.rand((rows, 1, streams, channels), device="cuda", generator=generator)
        * 0.2
        - 0.1
    ).to(dtype)
    x = (
        torch.rand((rows, 1, channels), device="cuda", generator=generator) * 0.2 - 0.1
    ).to(dtype)
    h_res = (
        torch.rand((rows, 1, streams, streams), device="cuda", generator=generator)
        * 0.2
        - 0.1
    ).to(dtype)
    h_post = (
        torch.rand((rows, 1, streams), device="cuda", generator=generator) * 0.2 - 0.1
    ).to(dtype)
    if mapping_fp32:
        h_res, h_post = h_res.float(), h_post.float()
    bias = torch.rand((channels,), device="cuda", generator=generator) * 0.2 - 0.1
    expected = (
        torch.einsum("...ij,...ic->...jc", h_res.float(), residual.float())
        + h_post.float().unsqueeze(-1) * (x.float() + bias).unsqueeze(-2)
    ).to(dtype)
    actual = flash_train.torch.h_post_bda_fwd(h_res, residual, h_post, x, bias)
    rtol, atol = TOLERANCES[dtype]
    assert torch.any(
        expected.abs() > atol + rtol * expected.abs()
    ), "reference cannot reject all-zero output"
    torch.testing.assert_close(actual, expected, rtol=rtol, atol=atol)
