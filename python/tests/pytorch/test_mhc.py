# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Tests of the mHC torch binding and its PyTorch layer: output shapes, dtypes, defaults, autograd wiring and rejected inputs."""

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from flash_train.flash_train_torch import mhc as ops
from flash_train.pytorch import mhc as layer

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="no visible HCU device")

DEVICE = torch.device("cuda")
F32 = torch.float32
F16 = torch.float16
BF16 = torch.bfloat16


def _rand(shape, dtype=F32, seed=0):
    """Uniform values in [-1, 1) of the dtype, drawn from a seeded HCU generator."""
    generator = torch.Generator(device=DEVICE)
    generator.manual_seed(seed)
    tensor = torch.rand(shape, generator=generator, device=DEVICE, dtype=F32) * 2 - 1
    return tensor if dtype == F32 else tensor.to(dtype)


def _leaf(shape, dtype=F32, seed=0):
    return _rand(shape, dtype=dtype, seed=seed).requires_grad_(True)


# --------------------------------------------------------------------------- h-aggregate
@pytest.mark.parametrize("dtype", [F32, BF16], ids=["fp32", "bf16"])
def test_h_aggregate_fwd_output(dtype):
    x, h_pre = _rand((3, 4, 4, 64), dtype, 1), _rand((3, 4, 4), dtype, 2)
    out = ops.h_aggregate_fwd(x=x, h_pre=h_pre)
    assert out.shape == (3, 4, 64)
    assert out.dtype == dtype and out.device.type == "cuda"


def test_h_aggregate_fwd_mixed_mapping():
    # An FP32 mapping over FP16 / BF16 activations; the output keeps the activation dtype.
    for dtype in (F16, BF16):
        x, h_pre = _rand((2, 3, 4, 64), dtype, 3), _rand((2, 3, 4), F32, 4)
        out = ops.h_aggregate_fwd(x=x, h_pre=h_pre)
        assert out.shape == (2, 3, 64) and out.dtype == dtype


def test_h_aggregate_fwd_out_into_caller_storage():
    x, h_pre = _rand((3, 4, 4, 64), F32, 5), _rand((3, 4, 4), F32, 6)
    out = torch.empty(3, 4, 64, device=DEVICE, dtype=F32)
    returned = ops.h_aggregate_fwd(x=x, h_pre=h_pre, out=out)
    assert returned.data_ptr() == out.data_ptr()
    again = ops.h_aggregate_fwd(x=x, h_pre=h_pre)
    assert torch.equal(out, again)


def test_h_aggregate_fwd_rejects_bad_out():
    x, h_pre = _rand((3, 4, 4, 64), BF16, 7), _rand((3, 4, 4), BF16, 8)
    with pytest.raises(ValueError, match="out must be a tensor on a cuda device"):
        ops.h_aggregate_fwd(x=x, h_pre=h_pre, out=torch.empty(3, 4, 64, device="cpu", dtype=BF16))
    with pytest.raises(ValueError, match="out must have shape"):
        ops.h_aggregate_fwd(x=x, h_pre=h_pre, out=torch.empty(3, 4, 63, device=DEVICE, dtype=BF16))
    with pytest.raises(ValueError, match="out dtype and device must match x"):
        ops.h_aggregate_fwd(x=x, h_pre=h_pre, out=torch.empty(3, 4, 64, device=DEVICE, dtype=F32))
    attached = torch.empty(3, 4, 64, device=DEVICE, dtype=BF16).requires_grad_(True)
    with pytest.raises(ValueError, match="out must be contiguous and detached"):
        ops.h_aggregate_fwd(x=x, h_pre=h_pre, out=attached)


def test_h_aggregate_fwd_rejects_cpu_and_ranks():
    x, h_pre = _rand((3, 4, 4, 64), F32, 9), _rand((3, 4, 4), F32, 10)
    with pytest.raises(ValueError, match="x must be a tensor on a cuda device"):
        ops.h_aggregate_fwd(x=x.cpu(), h_pre=h_pre)
    with pytest.raises(ValueError, match="h_pre must be a tensor on a cuda device"):
        ops.h_aggregate_fwd(x=x, h_pre=h_pre.cpu())
    with pytest.raises(ValueError, match="x must be"):
        ops.h_aggregate_fwd(x=_rand((3, 4, 64), F32, 11), h_pre=h_pre)
    with pytest.raises(ValueError, match="x must be"):
        ops.h_aggregate_fwd(x=x, h_pre=_rand((3, 4), F32, 12))


def test_h_aggregate_fwd_rejects_dtype_combinations():
    # The mapping alone may be FP32, or BF16 with BF16 activations; no FP16 mapping.
    x32, x16 = _rand((2, 2, 4, 64), F32, 13), _rand((2, 2, 4, 64), F16, 14)
    h16 = _rand((2, 2, 4), F16, 15)
    with pytest.raises(ValueError, match="unsupported tensor dtype combination"):
        ops.h_aggregate_fwd(x=x32, h_pre=h16)
    with pytest.raises(ValueError, match="unsupported tensor dtype combination"):
        ops.h_aggregate_fwd(x=x16, h_pre=h16)


def test_h_aggregate_fwd_rejects_int_x():
    # int32 passes the binding's own checks; the SDK rejects it when no primitive supports it.
    x, h_pre = _rand((2, 2, 4, 64), F32, 17).int(), _rand((2, 2, 4), F32, 18)
    with pytest.raises(RuntimeError):
        ops.h_aggregate_fwd(x=x, h_pre=h_pre)


@pytest.mark.parametrize(
    ("x_dtype", "h_dtype"),
    [(F32, F32), (BF16, BF16), (BF16, F32), (F16, F32), (F16, F16)],
    ids=["fp32", "bf16", "bf16-fp32", "fp16-fp32", "fp16-fp16"],
)
def test_h_aggregate_bwd_outputs(x_dtype, h_dtype):
    grad, x, h_pre = _rand((3, 4, 64), x_dtype, 19), _rand((3, 4, 4, 64), x_dtype, 20), _rand((3, 4, 4), h_dtype, 21)
    grad_x, grad_h = ops.h_aggregate_bwd(grad_aggregated=grad, x=x, h_pre=h_pre)
    assert grad_x.shape == x.shape and grad_x.dtype == x.dtype
    assert grad_h.shape == h_pre.shape and grad_h.dtype == h_dtype


def test_h_aggregate_bwd_rejects_cpu_and_ranks():
    grad, x, h_pre = _rand((3, 4, 64), F32, 22), _rand((3, 4, 4, 64), F32, 23), _rand((3, 4, 4), F32, 24)
    with pytest.raises(ValueError, match="grad_aggregated must be a tensor on a cuda device"):
        ops.h_aggregate_bwd(grad_aggregated=grad.cpu(), x=x, h_pre=h_pre)
    with pytest.raises(ValueError, match="grad_aggregated must be"):
        ops.h_aggregate_bwd(grad_aggregated=_rand((3, 4), F32, 25), x=x, h_pre=h_pre)


# --------------------------------------------------------------------------- h-post BDA
@pytest.mark.parametrize("dtype", [F32, BF16, F16], ids=["fp32", "bf16", "fp16"])
@pytest.mark.parametrize("with_bias", [True, False])
def test_h_post_bda_fwd_output(dtype, with_bias):
    h_res = _rand((2, 3, 4, 4), dtype, 30)
    residual, h_post, x = _rand((2, 3, 4, 64), dtype, 31), _rand((2, 3, 4), dtype, 32), _rand((2, 3, 64), dtype, 33)
    bias = _rand((64,), F32, 34) if with_bias else None
    out = ops.h_post_bda_fwd(h_res=h_res, residual=residual, h_post=h_post, x=x, bias=bias)
    assert out.shape == residual.shape and out.dtype == dtype and out.device.type == "cuda"


def test_h_post_bda_fwd_mixed_mapping():
    # FP32 mappings with BF16 activations (the layer's documented combination).
    h_res = _rand((2, 3, 4, 4), F32, 35)
    residual, h_post, x = _rand((2, 3, 4, 64), BF16, 36), _rand((2, 3, 4), F32, 37), _rand((2, 3, 64), BF16, 38)
    bias = _rand((64,), F32, 39)
    out = ops.h_post_bda_fwd(h_res=h_res, residual=residual, h_post=h_post, x=x, bias=bias)
    assert out.dtype == BF16 and out.shape == residual.shape


def test_h_post_bda_fwd_rejects_bad_inputs():
    h_res = _rand((2, 3, 4, 4), F32, 40)
    residual, h_post, x = _rand((2, 3, 4, 64), F32, 41), _rand((2, 3, 4), F32, 42), _rand((2, 3, 64), F32, 43)
    with pytest.raises(ValueError, match="h_res must be a tensor on a cuda device"):
        ops.h_post_bda_fwd(h_res=h_res.cpu(), residual=residual, h_post=h_post, x=x)
    with pytest.raises(ValueError, match="h_res must be"):
        ops.h_post_bda_fwd(h_res=_rand((2, 3, 4), F32, 44), residual=residual, h_post=h_post, x=x)
    with pytest.raises(ValueError, match="unsupported tensor dtype combination"):
        ops.h_post_bda_fwd(h_res=h_res, residual=residual, h_post=h_post, x=x.to(BF16))
    with pytest.raises(ValueError, match="bias must be FP32"):
        ops.h_post_bda_fwd(h_res=h_res, residual=residual, h_post=h_post, x=x, bias=_rand((64,), BF16, 45))


@pytest.mark.parametrize("dtype", [F32, BF16], ids=["fp32", "bf16"])
def test_h_post_bda_bwd_grad_bias_flags(dtype):
    grad_output = _rand((2, 3, 4, 64), dtype, 46)
    residual, h_res = _rand((2, 3, 4, 64), dtype, 47), _rand((2, 3, 4, 4), dtype, 48)
    h_post, x = _rand((2, 3, 4), dtype, 49), _rand((2, 3, 64), dtype, 50)
    bias = _rand((64,), F32, 51)
    base = dict(grad_output=grad_output, residual=residual, x=x, h_res=h_res, h_post=h_post, bias=bias)
    grad_residual, grad_x, grad_h_res, grad_h_post, grad_bias = ops.h_post_bda_bwd(**base, want_bias_gradient=True)
    assert grad_residual.shape == residual.shape and grad_residual.dtype == dtype
    assert grad_x.shape == x.shape and grad_x.dtype == dtype
    assert grad_h_res.shape == h_res.shape and grad_h_res.dtype == dtype
    assert grad_h_post.shape == h_post.shape and grad_h_post.dtype == dtype
    assert grad_bias.shape == (64,) and grad_bias.dtype == F32
    *_, stored = ops.h_post_bda_bwd(**base, want_bias_gradient=False, bias_from_stored_x=True)
    assert stored.dtype == dtype and stored.shape == (64,)
    *_, none = ops.h_post_bda_bwd(**base, want_bias_gradient=False, bias_from_stored_x=False)
    assert none is None


def test_h_post_bda_bwd_rejects_bad_inputs():
    grad_output = _rand((2, 3, 4, 64), F32, 52)
    residual, h_res = _rand((2, 3, 4, 64), F32, 53), _rand((2, 3, 4, 4), F32, 54)
    h_post, x = _rand((2, 3, 4), F32, 55), _rand((2, 3, 64), F32, 56)
    with pytest.raises(ValueError, match="residual must be"):
        ops.h_post_bda_bwd(
            grad_output=grad_output, residual=_rand((2, 3, 64), F32, 57), x=x, h_res=h_res, h_post=h_post
        )
    with pytest.raises(ValueError, match="bias must be FP32"):
        ops.h_post_bda_bwd(
            grad_output=grad_output, residual=residual, x=x, h_res=h_res, h_post=h_post, bias=_rand((64,), F16, 58)
        )
    with pytest.raises(ValueError, match="unsupported tensor dtype combination"):
        ops.h_post_bda_bwd(grad_output=grad_output.to(BF16), residual=residual, x=x, h_res=h_res, h_post=h_post)


# --------------------------------------------------------------------------- projection RMS
@pytest.mark.parametrize("dtype", [F32, BF16, F16], ids=["fp32", "bf16", "fp16"])
def test_proj_rms_fwd_output(dtype):
    x, weight = _rand((64, 512), dtype, 60), _rand((24, 512), dtype, 61)
    proj, r = ops.proj_rms_fwd(x=x, weight=weight)
    assert proj.shape == (64, 24) and proj.dtype == dtype
    assert r.shape == (64, 1) and r.dtype == dtype


@pytest.mark.parametrize("dtype", [F32, BF16], ids=["fp32", "bf16"])
def test_proj_rms_bwd_output(dtype):
    grad_proj, grad_r = _rand((64, 24), dtype, 62), _rand((64, 1), dtype, 63)
    x, weight = _rand((64, 512), dtype, 64), _rand((24, 512), dtype, 65)
    r = _rand((64, 1), dtype, 66).abs()
    grad_x, grad_weight = ops.proj_rms_bwd(grad_proj=grad_proj, grad_r=grad_r, x=x, weight=weight, r=r)
    assert grad_x.shape == x.shape and grad_x.dtype == dtype
    assert grad_weight.shape == weight.shape and grad_weight.dtype == dtype


def test_proj_rms_fwd_rejects_bad_inputs():
    x, weight = _rand((64, 512), F32, 67), _rand((24, 512), F32, 68)
    with pytest.raises(ValueError, match="x must be a tensor on a cuda device"):
        ops.proj_rms_fwd(x=x.cpu(), weight=weight)
    with pytest.raises(ValueError, match="x must be"):
        ops.proj_rms_fwd(x=_rand((64,), F32, 69), weight=weight)
    with pytest.raises(ValueError, match="unsupported floating tensor dtype"):
        ops.proj_rms_fwd(x=x.int(), weight=weight)
    with pytest.raises(ValueError, match="unsupported floating tensor dtype"):
        ops.proj_rms_fwd(x=x.to(torch.float64), weight=weight)
    with pytest.raises(RuntimeError):
        ops.proj_rms_fwd(x=x, weight=weight, eps=0.0)


def test_proj_rms_bwd_rejects_fp64():
    grad_proj, grad_r = _rand((64, 24), F32, 70), _rand((64, 1), F32, 71)
    x, weight = _rand((64, 512), F32, 72), _rand((24, 512), F32, 73)
    r = _rand((64, 1), F32, 74).abs()
    with pytest.raises(ValueError, match="unsupported floating tensor dtype"):
        ops.proj_rms_bwd(grad_proj=grad_proj.to(torch.float64), grad_r=grad_r, x=x, weight=weight, r=r)


# --------------------------------------------------------------------------- compute-H
@pytest.mark.parametrize("dtype", [F32, BF16, F16], ids=["fp32", "bf16", "fp16"])
@pytest.mark.parametrize("save_fp32_projection", [True, False])
def test_proj_rms_compute_h_fwd_output(dtype, save_fp32_projection):
    rows, outputs, channels, n = 128, 24, 512, 4
    x, weight = _rand((rows, channels), dtype, 75), _rand((outputs, channels), dtype, 76)
    alphas = [_rand((1,), F32, 77 + i) for i in range(3)]
    bias = _rand((outputs,), F32, 80)
    h_pre, h_post, h_res, r, proj = ops.proj_rms_compute_h_fwd(
        x=x,
        weight=weight,
        alpha_pre=alphas[0],
        alpha_post=alphas[1],
        alpha_res=alphas[2],
        bias=bias,
        n=n,
        save_fp32_projection=save_fp32_projection,
    )
    assert h_pre.shape == (rows, n) and h_post.shape == (rows, n)
    assert h_res.shape == (rows, outputs - 2 * n) and r.shape == (rows, 1)
    state_dtype = torch.promote_types(dtype, dtype)
    for tensor in (h_pre, h_post, h_res, r):
        assert tensor.dtype == state_dtype
    assert proj.shape == (rows, outputs)
    assert proj.dtype == (F32 if save_fp32_projection else state_dtype)


def test_proj_rms_compute_h_fwd_mixed_storage():
    # BF16 activations with an FP32 weight: the outputs are promoted to FP32.
    rows, outputs, channels, n = 128, 24, 512, 4
    x, weight = _rand((rows, channels), BF16, 81), _rand((outputs, channels), F32, 82)
    alphas = [_rand((1,), F32, 83) for _ in range(3)]
    bias = _rand((outputs,), F32, 84)
    outputs_ = ops.proj_rms_compute_h_fwd(
        x=x, weight=weight, alpha_pre=alphas[0], alpha_post=alphas[1], alpha_res=alphas[2], bias=bias, n=n
    )
    h_pre, h_post, h_res, r, proj = outputs_
    assert all(tensor.dtype == F32 for tensor in (h_pre, h_post, h_res, r, proj))


def test_proj_rms_compute_h_fwd_rejects_bad_inputs():
    x, weight = _rand((128, 512), F32, 85), _rand((24, 512), F32, 86)
    alphas = [_rand((1,), F32, 87) for _ in range(3)]
    bias = _rand((24,), F32, 88)
    with pytest.raises(ValueError, match="bias must be a tensor on a cuda device"):
        ops.proj_rms_compute_h_fwd(
            x=x, weight=weight, alpha_pre=alphas[0], alpha_post=alphas[1], alpha_res=alphas[2], bias=bias.cpu(), n=4
        )
    with pytest.raises(ValueError, match="must be FP32"):
        ops.proj_rms_compute_h_fwd(
            x=x,
            weight=weight,
            alpha_pre=alphas[0].to(BF16),
            alpha_post=alphas[1],
            alpha_res=alphas[2],
            bias=bias,
            n=4,
        )
    with pytest.raises(ValueError, match="must be FP32"):
        ops.proj_rms_compute_h_fwd(
            x=x, weight=weight, alpha_pre=alphas[0], alpha_post=alphas[1], alpha_res=alphas[2], bias=bias.to(BF16), n=4
        )


@pytest.mark.parametrize("dtype", [F32, BF16], ids=["fp32", "bf16"])
def test_proj_rms_compute_h_bwd_output(dtype):
    rows, outputs, channels, n = 128, 24, 512, 4
    x, weight = _rand((rows, channels), dtype, 89), _rand((outputs, channels), dtype, 90)
    alphas = [_rand((1,), F32, 91 + i) for i in range(3)]
    h_pre, h_post = _rand((rows, n), dtype, 94), _rand((rows, n), dtype, 95)
    r = _rand((rows, 1), dtype, 97).abs()
    proj = _rand((rows, outputs), dtype, 98)
    grads = [_rand((rows, n), dtype, 99), _rand((rows, n), dtype, 100), _rand((rows, outputs - 2 * n), dtype, 101)]
    grad_x, grad_weight, grad_alpha, grad_bias = ops.proj_rms_compute_h_bwd(
        grad_h_pre=grads[0],
        grad_h_post=grads[1],
        grad_h_res=grads[2],
        grad_r=_rand((rows, 1), dtype, 102),
        h_pre=h_pre,
        h_post=h_post,
        proj=proj,
        r=r,
        x=x,
        weight=weight,
        alpha_pre=alphas[0],
        alpha_post=alphas[1],
        alpha_res=alphas[2],
        n=n,
    )
    assert grad_x.shape == x.shape and grad_x.dtype == dtype
    assert grad_weight.shape == weight.shape and grad_weight.dtype == dtype
    assert grad_alpha.shape == (3,) and grad_alpha.dtype == F32
    assert grad_bias.shape == (outputs,) and grad_bias.dtype == F32


# --------------------------------------------------------------------------- Sinkhorn
@pytest.mark.parametrize("dtype", [F32, BF16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("iterations", [0, 1, 10])
def test_sinkhorn_fwd_output(dtype, iterations):
    logits = _rand((16, 8, 8), dtype, 103)
    out, m_init = ops.sinkhorn_fwd(logits=logits, num_iterations=iterations)
    assert out.shape == logits.shape and out.dtype == dtype
    assert m_init.shape == (16, 8, 8) and m_init.dtype == F32


def test_sinkhorn_fwd_shapes():
    matrix, m_init = ops.sinkhorn_fwd(logits=_rand((8, 8), F32, 104), num_iterations=1)
    assert matrix.shape == (8, 8) and m_init.shape == (1, 8, 8)
    batched, m_init = ops.sinkhorn_fwd(logits=_rand((2, 3, 8, 8), F32, 105), num_iterations=4)
    assert batched.shape == (2, 3, 8, 8) and m_init.shape == (6, 8, 8)


def test_sinkhorn_fwd_rejects_bad_inputs():
    with pytest.raises(ValueError, match="logits must be matrices"):
        ops.sinkhorn_fwd(logits=_rand((8,), F32, 106), num_iterations=1)
    with pytest.raises(ValueError, match="unsupported floating tensor dtype"):
        ops.sinkhorn_fwd(logits=_rand((4, 4), F32, 107).int(), num_iterations=1)
    with pytest.raises(ValueError, match="unsupported floating tensor dtype"):
        ops.sinkhorn_fwd(logits=_rand((4, 4), F32, 108).to(torch.float64), num_iterations=1)
    with pytest.raises(ValueError, match="logits must be a tensor on a cuda device"):
        ops.sinkhorn_fwd(logits=_rand((4, 4), F32, 109).cpu(), num_iterations=1)


@pytest.mark.parametrize("dtype", [F32, BF16], ids=["fp32", "bf16"])
def test_sinkhorn_bwd_output(dtype):
    grad_output, m_init = _rand((16, 8, 8), dtype, 110), _rand((16, 8, 8), F32, 111)
    grad_logits = ops.sinkhorn_bwd(grad_output=grad_output, m_init=m_init, num_iterations=3)
    assert grad_logits.shape == grad_output.shape and grad_logits.dtype == dtype


def test_sinkhorn_bwd_rejects_bad_inputs():
    grad_output, m_init = _rand((16, 8, 8), F32, 112), _rand((16, 8, 8), F32, 113)
    with pytest.raises(ValueError, match="m_init must be FP32"):
        ops.sinkhorn_bwd(grad_output=grad_output, m_init=m_init.to(BF16), num_iterations=3)
    # A CPU m_init is caught by the is_cuda check, which precedes the same-device check.
    with pytest.raises(ValueError, match="m_init must be a tensor on a cuda device"):
        ops.sinkhorn_bwd(grad_output=grad_output, m_init=m_init.cpu(), num_iterations=3)


# --------------------------------------------------------------------------- the layer's autograd classes
@pytest.mark.parametrize("dtype", [F32, BF16], ids=["fp32", "bf16"])
def test_fused_sinkhorn_autograd(dtype):
    logits = _leaf((16, 8, 8), dtype, 114)
    grad_output = _rand((16, 8, 8), dtype, 115)
    out = layer.fused_sinkhorn(logits, 5)
    assert out.dtype == dtype
    out.backward(grad_output)
    assert logits.grad is not None and logits.grad.shape == logits.shape and logits.grad.dtype == dtype
    fresh = _leaf((16, 8, 8), dtype, 116)
    layer.FusedSinkhorn.apply(fresh, 5, 1e-5).backward(grad_output)
    assert fresh.grad is not None


@pytest.mark.parametrize(
    ("x_dtype", "h_dtype"),
    [(F32, F32), (BF16, BF16), (BF16, F32)],
    ids=["fp32", "bf16", "bf16-fp32"],
)
def test_fused_h_aggregate_autograd(x_dtype, h_dtype):
    x, h_pre = _leaf((3, 4, 4, 64), x_dtype, 117), _leaf((3, 4, 4), h_dtype, 118)
    grad_output = _rand((3, 4, 64), x_dtype, 119)
    out = layer.fused_h_aggregate(x, h_pre)
    assert out.dtype == x_dtype
    out.backward(grad_output)
    assert x.grad.shape == x.shape and x.grad.dtype == x_dtype
    assert h_pre.grad.shape == h_pre.shape and h_pre.grad.dtype == h_dtype


def test_fused_h_aggregate_into_autograd():
    x, h_pre = _leaf((3, 4, 4, 64), BF16, 120), _leaf((3, 4, 4), BF16, 121)
    out = torch.empty(3, 4, 64, device=DEVICE, dtype=BF16)
    grad_output = _rand((3, 4, 64), BF16, 122)
    returned = layer.FusedHAggregateInto.apply(x, h_pre, out)
    assert returned.data_ptr() == out.data_ptr()
    returned.backward(grad_output)
    assert x.grad is not None and x.grad.dtype == BF16
    assert h_pre.grad is not None and h_pre.grad.dtype == BF16
    overlapping = x[:, :, 0, :]
    with pytest.raises(ValueError, match="must not overlap its inputs"):
        layer.FusedHAggregateInto.apply(x, h_pre, overlapping)


@pytest.mark.parametrize("bias_dtype", [F32, BF16], ids=["fp32-bias", "bf16-bias"])
def test_fused_h_post_bda_autograd(bias_dtype):
    h_res = _leaf((2, 3, 4, 4), BF16, 123)
    residual, h_post, x = _leaf((2, 3, 4, 64), BF16, 124), _leaf((2, 3, 4), BF16, 125), _leaf((2, 3, 64), BF16, 126)
    bias = _leaf((64,), bias_dtype, 127)
    grad_output = _rand((2, 3, 4, 64), BF16, 128)
    out = layer.fused_h_post_bda(h_res, residual, h_post, x, bias)
    assert out.dtype == BF16 and out.shape == residual.shape
    out.backward(grad_output)
    for tensor, shape in ((h_res, (2, 3, 4, 4)), (residual, (2, 3, 4, 64)), (h_post, (2, 3, 4)), (x, (2, 3, 64))):
        assert tensor.grad is not None and tensor.grad.shape == shape and tensor.grad.dtype == BF16
    assert bias.grad is not None and bias.grad.shape == (64,) and bias.grad.dtype == bias_dtype


def test_fused_h_post_bda_without_bias():
    h_res = _leaf((2, 3, 4, 4), BF16, 129)
    residual, h_post, x = _leaf((2, 3, 4, 64), BF16, 130), _leaf((2, 3, 4), BF16, 131), _leaf((2, 3, 64), BF16, 132)
    out = layer.fused_h_post_bda(h_res, residual, h_post, x, None)
    out.backward(_rand((2, 3, 4, 64), BF16, 133))
    assert h_res.grad is not None and residual.grad is not None


def test_fused_proj_rms_autograd():
    x, weight = _leaf((64, 512), BF16, 134), _leaf((24, 512), BF16, 135)
    proj, r = layer.fused_proj_rms(x, weight)
    assert proj.shape == (64, 24) and r.shape == (64, 1)
    torch.autograd.backward((proj, r), (_rand((64, 24), BF16, 136), _rand((64, 1), BF16, 137)))
    assert x.grad is not None and x.grad.shape == x.shape and x.grad.dtype == BF16
    assert weight.grad is not None and weight.grad.shape == weight.shape and weight.grad.dtype == BF16


def test_fused_proj_rms_compute_h_autograd():
    rows, outputs, channels, n = 128, 24, 512, 4
    x, weight = _leaf((rows, channels), BF16, 138), _leaf((outputs, channels), BF16, 139)
    alphas = [_leaf((1,), BF16, 140 + i) for i in range(3)]
    bias = _leaf((outputs,), BF16, 143)
    h_pre, h_post, h_res, r = layer.fused_proj_rms_compute_h(x, weight, *alphas, bias, n)
    assert h_pre.shape == (rows, n) and h_post.shape == (rows, n)
    assert h_res.shape == (rows, outputs - 2 * n) and r.shape == (rows, 1)
    grads = (
        _rand((rows, n), BF16, 144),
        _rand((rows, n), BF16, 145),
        _rand((rows, outputs - 2 * n), BF16, 146),
        _rand((rows, 1), BF16, 147),
    )
    torch.autograd.backward((h_pre, h_post, h_res, r), grads)
    assert x.grad.dtype == BF16 and weight.grad.dtype == BF16 and bias.grad.dtype == BF16
    for alpha in alphas:
        assert alpha.grad is not None and alpha.grad.shape == alpha.shape and alpha.grad.dtype == BF16


# --------------------------------------------------------------------------- common behaviours
def test_layer_accepts_non_contiguous_inputs():
    x, h_pre = _rand((3, 4, 4, 128), BF16, 148)[..., :64], _rand((3, 4, 4), BF16, 149)
    assert not x.is_contiguous()
    out = layer.fused_h_aggregate(x, h_pre)
    reference = layer.fused_h_aggregate(x.contiguous(), h_pre)
    assert torch.equal(out, reference)


@pytest.mark.parametrize("dtype", [F32, BF16], ids=["fp32", "bf16"])
def test_binding_non_contiguous_rejected(dtype):
    x = _rand((3, 4, 4, 128), dtype, 150)[..., :64]
    h_pre = _rand((3, 4, 4), dtype, 151)
    with pytest.raises(ValueError, match="non-contiguous"):
        ops.h_aggregate_fwd(x=x, h_pre=h_pre)


def test_ops_on_side_stream():
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        proj, r = ops.proj_rms_fwd(x=_rand((64, 512), BF16, 152), weight=_rand((24, 512), BF16, 153))
        out, _ = ops.sinkhorn_fwd(logits=_rand((16, 8, 8), BF16, 154), num_iterations=2)
        aggregated = layer.fused_h_aggregate(_rand((3, 4, 4, 64), BF16, 155), _rand((3, 4, 4), BF16, 156))
    stream.synchronize()
    assert proj.shape == (64, 24) and r.shape == (64, 1) and out.shape == (16, 8, 8)
    assert aggregated.shape == (3, 4, 64)


@pytest.mark.parametrize("use_reentrant", [False, True])
def test_layer_checkpoint(use_reentrant):
    x, weight = _leaf((64, 512), BF16, 157), _leaf((24, 512), BF16, 158)
    logits = _leaf((16, 8, 8), BF16, 159)

    def run_proj(x_, weight_):
        proj, _ = layer.fused_proj_rms(x_, weight_)
        return proj

    checkpoint(run_proj, x, weight, use_reentrant=use_reentrant).sum().backward()
    assert x.grad is not None and weight.grad is not None
    assert x.grad.dtype == BF16 and weight.grad.dtype == BF16

    def run_sinkhorn(logits_):
        return layer.fused_sinkhorn(logits_, 3)

    checkpoint(run_sinkhorn, logits, use_reentrant=use_reentrant).sum().backward()
    assert logits.grad is not None and logits.grad.dtype == BF16


def test_is_hip_available():
    assert layer.is_hip_available() is True
