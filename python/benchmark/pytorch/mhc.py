# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""The ten mHC operators of the torch binding: sinkhorn_fwd, sinkhorn_bwd, h_aggregate_fwd, h_aggregate_bwd,
h_post_bda_fwd, h_post_bda_bwd, proj_rms_fwd, proj_rms_bwd, proj_rms_compute_h_fwd and proj_rms_compute_h_bwd.

A definition's ``make_args`` maps its shape tuple to the call's arguments. The tuple's meaning per family:

* h_aggregate_fwd, h_aggregate_bwd, h_post_bda_fwd, h_post_bda_bwd: (T, N, C), the tokens of the flattened
  (S, B) batch with B kept at one, the stream count and the hidden width; x is (T, 1, N, C), h_pre and
  h_post (T, 1, N), h_res (T, 1, N, N).
* proj_rms_fwd, proj_rms_bwd: (M, N, K), the rows, the projection outputs and the reduction; x is (M, K),
  weight (N, K), the RMS factor r (M, 1).
* proj_rms_compute_h_fwd, proj_rms_compute_h_bwd: (M, n, K), the rows, the mHC stream count and the
  reduction; weight is (n * n + 2 * n, K) and h_res is n * n wide; the alphas and the bias stay FP32.
* sinkhorn_fwd, sinkhorn_bwd: (B, N, I), the matrices, their size and the normalization iterations; the
  logits are (B, N, N) and m_init the FP32 softmax(logits) + eps state the backward rewinds.

The h_aggregate shapes are DeepSeek-V4-Flash/Pro's (N 4, width 4096 and 7168), the projection shapes the
fused_mHC large configuration's (N 24, K = n * C with C 4096 and 7168).
"""

import torch

from .registry import register

_SEED = 2026
_DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}

# DeepSeek-V4-Flash/Pro: N 4, hidden width 4096 and 7168.
_AGGREGATE_SUITES = [
    (4096, 4, 4096),
    (8192, 4, 4096),
    (16384, 4, 4096),
    (32768, 4, 4096),
    (4096, 4, 7168),
    (8192, 4, 7168),
    (16384, 4, 7168),
    (32768, 4, 7168),
]

# The fused_mHC large configuration: N 24, K = n * C.
_PROJECTION_SUITES = [
    (4096, 24, 16384),
    (8192, 24, 16384),
    (16384, 24, 16384),
    (32768, 24, 16384),
    (4096, 24, 28672),
    (8192, 24, 28672),
    (16384, 24, 28672),
    (32768, 24, 28672),
]

# The compute-h split of the same widths, N 4.
_COMPUTE_H_SUITES = [
    (4096, 4, 16384),
    (8192, 4, 16384),
    (16384, 4, 16384),
    (32768, 4, 16384),
    (4096, 4, 28672),
    (8192, 4, 28672),
    (16384, 4, 28672),
    (32768, 4, 28672),
]

# The Sinkhorn matrices: 20 normalization iterations of N 4.
_SINKHORN_SUITES = [(4096, 4, 20), (8192, 4, 20), (16384, 4, 20), (32768, 4, 20)]


def _generator():
    return torch.Generator(device="cuda").manual_seed(_SEED)


def _rand(shape, dtype, generator):
    return (torch.rand(shape, device="cuda", generator=generator) * 0.2 - 0.1).to(dtype)


def _check(shape, dimensions=3):
    if len(shape) != dimensions or min(shape) <= 0:
        raise ValueError(f"shape expects {dimensions} positive dimensions")


# ----------------------------------------------------------------------------- torch references
def _aggregate(x, h_pre):
    return (x.float() * h_pre.float().unsqueeze(-1)).sum(-2)


def _post_bda(h_res, residual, h_post, x, bias):
    return torch.einsum("...ij,...id->...jd", h_res.float(), residual.float()) + h_post.float().unsqueeze(-1) * (
        x.float() + bias.float()
    ).unsqueeze(-2)


def _projection(x, weight, eps):
    proj = x.float() @ weight.float().T
    r = 1 / (x.float().square().mean(-1, keepdim=True).sqrt() + eps)
    return proj, r


def _compute_h(x, weight, alpha_pre, alpha_post, alpha_res, bias, n, eps, h_eps):
    proj = x.float() @ weight.float().T
    r = x.float().square().mean(-1, keepdim=True).sqrt()
    normalized = proj / (r + eps)
    pre = (normalized[:, :n] * alpha_pre.float() + bias.float()[:n]).sigmoid() + h_eps
    post = 2 * (normalized[:, n : 2 * n] * alpha_post.float() + bias.float()[n : 2 * n]).sigmoid()
    res = normalized[:, 2 * n :] * alpha_res.float() + bias.float()[2 * n :]
    return pre, post, res, r, proj


def _normalize(state, iterations, eps):
    # Megatron: the initial softmax is the first row normalization.
    for step in range(iterations):
        if step > 0:
            state = state / (state.sum(-1, keepdim=True) + eps)
        state = state / (state.sum(-2, keepdim=True) + eps)
    return state


# ----------------------------------------------------------------------------- h_aggregate
def _aggregate_args(shape, dtype):
    _check(shape)
    tokens, streams, width = shape
    generator = _generator()
    x = _rand((tokens, 1, streams, width), dtype, generator)
    h_pre = _rand((tokens, 1, streams), dtype, generator)
    return (x, h_pre)


def _aggregate_fwd_baseline(args):
    x, h_pre = args
    return _aggregate(x, h_pre).to(x.dtype)


def _ftrain_aggregate_fwd(args):
    from flash_train.flash_train_torch import mhc

    x, h_pre = args
    return mhc.h_aggregate_fwd(x=x, h_pre=h_pre)


register(
    {
        "name": "h_aggregate_fwd",
        "precisions": ["fp32"],
        "dtypes": {"fp32": torch.float32},
        "make_args": _aggregate_args,
        "baseline": {"name": "PyTorch composition", "call": _aggregate_fwd_baseline},
        "ftrain": {"name": "flash_train.flash_train_torch.h_aggregate_fwd", "call": _ftrain_aggregate_fwd},
        "suites": {"standard": _AGGREGATE_SUITES},
    }
)


def _aggregate_bwd_args(shape, dtype):
    tokens, streams, width = shape
    generator = _generator()
    grad_aggregated = _rand((tokens, 1, width), dtype, generator)
    x = _rand((tokens, 1, streams, width), dtype, generator)
    h_pre = _rand((tokens, 1, streams), dtype, generator)
    return (grad_aggregated, x, h_pre)


def _aggregate_bwd_baseline(args):
    grad_aggregated, x, h_pre = args
    grad, score, hidden = grad_aggregated.float(), x.float(), h_pre.float()
    return (grad.unsqueeze(-2) * hidden.unsqueeze(-1)).to(x.dtype), (grad.unsqueeze(-2) * score).sum(-1)


def _ftrain_aggregate_bwd(args):
    from flash_train.flash_train_torch import mhc

    grad_aggregated, x, h_pre = args
    return mhc.h_aggregate_bwd(grad_aggregated=grad_aggregated, x=x, h_pre=h_pre)


register(
    {
        "name": "h_aggregate_bwd",
        "precisions": ["fp32"],
        "dtypes": {"fp32": torch.float32},
        "make_args": _aggregate_bwd_args,
        "baseline": {"name": "PyTorch composition", "call": _aggregate_bwd_baseline},
        "ftrain": {"name": "flash_train.flash_train_torch.h_aggregate_bwd", "call": _ftrain_aggregate_bwd},
        "suites": {"standard": _AGGREGATE_SUITES},
    }
)


# ----------------------------------------------------------------------------- h_post_bda
def _post_bda_args(shape, dtype):
    _check(shape)
    tokens, streams, width = shape
    generator = _generator()
    h_res = _rand((tokens, 1, streams, streams), dtype, generator)
    residual = _rand((tokens, 1, streams, width), dtype, generator)
    h_post = _rand((tokens, 1, streams), dtype, generator)
    x = _rand((tokens, 1, width), dtype, generator)
    bias = _rand((width,), torch.float32, generator)
    return (h_res, residual, h_post, x, bias)


def _post_bda_fwd_baseline(args):
    h_res, residual, h_post, x, bias = args
    return _post_bda(h_res, residual, h_post, x, bias).to(x.dtype)


def _ftrain_post_bda_fwd(args):
    from flash_train.flash_train_torch import mhc

    h_res, residual, h_post, x, bias = args
    return mhc.h_post_bda_fwd(h_res=h_res, residual=residual, h_post=h_post, x=x, bias=bias)


register(
    {
        "name": "h_post_bda_fwd",
        "precisions": ["bf16", "fp16", "fp32"],
        "dtypes": _DTYPES,
        "make_args": _post_bda_args,
        "baseline": {"name": "PyTorch composition", "call": _post_bda_fwd_baseline},
        "ftrain": {"name": "flash_train.flash_train_torch.h_post_bda_fwd", "call": _ftrain_post_bda_fwd},
        "suites": {"standard": _AGGREGATE_SUITES},
    }
)


def _post_bda_bwd_args(shape, dtype):
    tokens, streams, width = shape
    generator = _generator()
    grad_output = _rand((tokens, 1, streams, width), dtype, generator)
    residual = _rand((tokens, 1, streams, width), dtype, generator)
    x = _rand((tokens, 1, width), dtype, generator)
    bias = _rand((width,), torch.float32, generator)
    h_res = _rand((tokens, 1, streams, streams), dtype, generator)
    h_post = _rand((tokens, 1, streams), dtype, generator)
    leaves = tuple(t.detach().float().requires_grad_() for t in (residual, x, h_res, h_post, bias))
    output = _post_bda(leaves[2], leaves[0], leaves[3], leaves[1], leaves[4])
    return (grad_output, residual, x, h_res, h_post, bias, leaves, output, grad_output.float())


def _post_bda_bwd_baseline(args):
    _, residual, x, h_res, h_post, bias, leaves, output, incoming = args
    grads = torch.autograd.grad(output, leaves, incoming, retain_graph=True)
    return tuple(g.to(t.dtype) for g, t in zip(grads, (residual, x, h_res, h_post, bias)))


def _ftrain_post_bda_bwd(args):
    from flash_train.flash_train_torch import mhc

    grad_output, residual, x, h_res, h_post, bias, _, _, _ = args
    return mhc.h_post_bda_bwd(
        grad_output=grad_output,
        residual=residual,
        x=x,
        h_res=h_res,
        h_post=h_post,
        bias=bias,
        want_bias_gradient=True,
    )


register(
    {
        "name": "h_post_bda_bwd",
        "precisions": ["bf16", "fp16", "fp32"],
        "dtypes": _DTYPES,
        "make_args": _post_bda_bwd_args,
        "baseline": {"name": "PyTorch backward (forward excluded)", "call": _post_bda_bwd_baseline},
        "ftrain": {"name": "flash_train.flash_train_torch.h_post_bda_bwd", "call": _ftrain_post_bda_bwd},
        "suites": {"standard": _AGGREGATE_SUITES},
    }
)


# ----------------------------------------------------------------------------- proj_rms
def _proj_rms_args(shape, dtype):
    _check(shape)
    rows, outputs, reduction = shape
    generator = _generator()
    x = _rand((rows, reduction), dtype, generator)
    weight = _rand((outputs, reduction), dtype, generator)
    return (x, weight, 1e-6)


def _proj_rms_fwd_baseline(args):
    x, weight, eps = args
    return tuple(t.to(x.dtype) for t in _projection(x, weight, eps))


def _ftrain_proj_rms_fwd(args):
    from flash_train.flash_train_torch import mhc

    x, weight, eps = args
    return mhc.proj_rms_fwd(x=x, weight=weight, eps=eps)


register(
    {
        "name": "proj_rms_fwd",
        "precisions": ["bf16", "fp16", "fp32"],
        "dtypes": _DTYPES,
        "make_args": _proj_rms_args,
        "baseline": {"name": "PyTorch composition", "call": _proj_rms_fwd_baseline},
        "ftrain": {"name": "flash_train.flash_train_torch.proj_rms_fwd", "call": _ftrain_proj_rms_fwd},
        "suites": {"standard": _PROJECTION_SUITES},
    }
)


def _proj_rms_bwd_args(shape, dtype):
    rows, outputs, reduction = shape
    generator = _generator()
    grad_proj = _rand((rows, outputs), dtype, generator)
    grad_r = _rand((rows, 1), dtype, generator)
    x = _rand((rows, reduction), dtype, generator)
    weight = _rand((outputs, reduction), dtype, generator)
    eps = 1e-6
    leaves = tuple(t.detach().float().requires_grad_() for t in (x, weight))
    proj, r = _projection(leaves[0], leaves[1], eps)
    return (
        grad_proj,
        grad_r,
        x,
        weight,
        r.detach().to(x.dtype),
        eps,
        leaves,
        (proj, r),
        (grad_proj.float(), grad_r.float()),
    )


def _proj_rms_bwd_baseline(args):
    _, _, x, weight, _, _, leaves, outputs, incoming = args
    grads = torch.autograd.grad(outputs, leaves, incoming, retain_graph=True)
    return grads[0].to(x.dtype), grads[1].to(weight.dtype)


def _ftrain_proj_rms_bwd(args):
    from flash_train.flash_train_torch import mhc

    grad_proj, grad_r, x, weight, r, eps, _, _, _ = args
    return mhc.proj_rms_bwd(grad_proj=grad_proj, grad_r=grad_r, x=x, weight=weight, r=r, eps=eps)


register(
    {
        "name": "proj_rms_bwd",
        "precisions": ["bf16", "fp16", "fp32"],
        "dtypes": _DTYPES,
        "make_args": _proj_rms_bwd_args,
        "baseline": {"name": "PyTorch backward (forward excluded)", "call": _proj_rms_bwd_baseline},
        "ftrain": {"name": "flash_train.flash_train_torch.proj_rms_bwd", "call": _ftrain_proj_rms_bwd},
        "suites": {"standard": _PROJECTION_SUITES},
    }
)


# ----------------------------------------------------------------------------- proj_rms_compute_h
def _compute_h_args(shape, dtype):
    _check(shape)
    rows, streams, reduction = shape
    outputs = streams * streams + 2 * streams
    generator = _generator()
    x = _rand((rows, reduction), dtype, generator)
    weight = _rand((outputs, reduction), dtype, generator)
    alpha_pre = torch.ones((1,), device="cuda", dtype=torch.float32)
    alpha_post = torch.ones((1,), device="cuda", dtype=torch.float32)
    alpha_res = torch.ones((1,), device="cuda", dtype=torch.float32)
    bias = _rand((outputs,), torch.float32, generator)
    return (x, weight, alpha_pre, alpha_post, alpha_res, bias, streams, 1e-6, 1e-6)


def _compute_h_fwd_baseline(args):
    x, weight, alpha_pre, alpha_post, alpha_res, bias, n, eps, h_eps = args
    outputs = _compute_h(x, weight, alpha_pre, alpha_post, alpha_res, bias, n, eps, h_eps)
    return tuple(t.to(x.dtype) for t in outputs)


def _ftrain_compute_h_fwd(args):
    from flash_train.flash_train_torch import mhc

    x, weight, alpha_pre, alpha_post, alpha_res, bias, n, eps, h_eps = args
    return mhc.proj_rms_compute_h_fwd(
        x=x,
        weight=weight,
        alpha_pre=alpha_pre,
        alpha_post=alpha_post,
        alpha_res=alpha_res,
        bias=bias,
        n=n,
        eps=eps,
        compute_h_eps=h_eps,
    )


register(
    {
        "name": "proj_rms_compute_h_fwd",
        "precisions": ["bf16", "fp16", "fp32"],
        "dtypes": _DTYPES,
        "make_args": _compute_h_args,
        "baseline": {"name": "PyTorch composition", "call": _compute_h_fwd_baseline},
        "ftrain": {"name": "flash_train.flash_train_torch.proj_rms_compute_h_fwd", "call": _ftrain_compute_h_fwd},
        "suites": {"standard": _COMPUTE_H_SUITES},
    }
)


def _compute_h_bwd_args(shape, dtype):
    rows, streams, reduction = shape
    outputs = streams * streams + 2 * streams
    generator = _generator()
    grad_h_pre = _rand((rows, streams), dtype, generator)
    grad_h_post = _rand((rows, streams), dtype, generator)
    grad_h_res = _rand((rows, streams * streams), dtype, generator)
    grad_r = _rand((rows, 1), dtype, generator)
    x = _rand((rows, reduction), dtype, generator)
    weight = _rand((outputs, reduction), dtype, generator)
    alpha_pre = torch.ones((1,), device="cuda", dtype=torch.float32)
    alpha_post = torch.ones((1,), device="cuda", dtype=torch.float32)
    alpha_res = torch.ones((1,), device="cuda", dtype=torch.float32)
    eps, h_eps = 1e-6, 1e-6
    leaves = tuple(t.detach().float().requires_grad_() for t in (x, weight, alpha_pre, alpha_post, alpha_res))
    bias = torch.zeros(outputs, device="cuda", requires_grad=True)
    h_pre, h_post, h_res, r, proj = _compute_h(*leaves, bias, streams, eps, h_eps)
    incoming = tuple(g.float() for g in (grad_h_pre, grad_h_post, grad_h_res, grad_r))
    return (
        grad_h_pre,
        grad_h_post,
        grad_h_res,
        grad_r,
        h_pre.detach().to(dtype),
        h_post.detach().to(dtype),
        h_res.detach().to(dtype),
        r.detach().to(dtype),
        proj.detach().to(dtype),
        x,
        weight,
        alpha_pre,
        alpha_post,
        alpha_res,
        streams,
        eps,
        h_eps,
        leaves,
        bias,
        (h_pre, h_post, h_res, r),
        incoming,
    )


def _compute_h_bwd_baseline(args):
    _, _, _, _, _, _, _, _, _, x, weight, _, _, _, _, _, _, leaves, bias, outputs, incoming = args
    grads = torch.autograd.grad(outputs, (*leaves, bias), incoming, retain_graph=True)
    gx, gw, ga, gb, gc, g_bias = grads
    return gx.to(x.dtype), gw.to(weight.dtype), torch.cat((ga, gb, gc)), g_bias


def _ftrain_compute_h_bwd(args):
    from flash_train.flash_train_torch import mhc

    (
        grad_h_pre,
        grad_h_post,
        grad_h_res,
        grad_r,
        h_pre,
        h_post,
        h_res,
        r,
        proj,
        x,
        weight,
        alpha_pre,
        alpha_post,
        alpha_res,
        n,
        eps,
        h_eps,
        *_,
    ) = args
    return mhc.proj_rms_compute_h_bwd(
        grad_h_pre=grad_h_pre,
        grad_h_post=grad_h_post,
        grad_h_res=grad_h_res,
        grad_r=grad_r,
        h_pre=h_pre,
        h_post=h_post,
        proj=proj,
        r=r,
        x=x,
        weight=weight,
        alpha_pre=alpha_pre,
        alpha_post=alpha_post,
        alpha_res=alpha_res,
        n=n,
        eps=eps,
        compute_h_eps=h_eps,
    )


register(
    {
        "name": "proj_rms_compute_h_bwd",
        "precisions": ["bf16", "fp16", "fp32"],
        "dtypes": _DTYPES,
        "make_args": _compute_h_bwd_args,
        "baseline": {"name": "PyTorch backward (forward excluded)", "call": _compute_h_bwd_baseline},
        "ftrain": {"name": "flash_train.flash_train_torch.proj_rms_compute_h_bwd", "call": _ftrain_compute_h_bwd},
        "suites": {"standard": _COMPUTE_H_SUITES},
    }
)


# ----------------------------------------------------------------------------- sinkhorn
def _sinkhorn_args(shape, dtype):
    _check(shape)
    batch, size, iterations = shape
    logits = _rand((batch, size, size), dtype, _generator())
    return (logits, iterations, 1e-6)


def _sinkhorn_fwd_baseline(args):
    logits, iterations, eps = args
    state = logits.float().softmax(-1) + eps
    return _normalize(state, iterations, eps).to(logits.dtype), state


def _ftrain_sinkhorn_fwd(args):
    from flash_train.flash_train_torch import mhc

    logits, iterations, eps = args
    return mhc.sinkhorn_fwd(logits=logits, num_iterations=iterations, eps=eps)


register(
    {
        "name": "sinkhorn_fwd",
        "precisions": ["bf16", "fp16", "fp32"],
        "dtypes": _DTYPES,
        "make_args": _sinkhorn_args,
        "baseline": {"name": "PyTorch composition", "call": _sinkhorn_fwd_baseline},
        "ftrain": {"name": "flash_train.flash_train_torch.sinkhorn_fwd", "call": _ftrain_sinkhorn_fwd},
        "suites": {"standard": _SINKHORN_SUITES},
    }
)


def _sinkhorn_bwd_args(shape, dtype):
    batch, size, iterations = shape
    generator = _generator()
    grad_output = _rand((batch, size, size), dtype, generator)
    eps = 1e-6
    m_init = _rand((batch, size, size), torch.float32, generator).softmax(-1) + eps
    state = m_init.detach().requires_grad_()
    output = _normalize(state, iterations, eps)
    return (grad_output, m_init, iterations, eps, state, output, grad_output.float(), m_init - eps)


def _sinkhorn_bwd_baseline(args):
    grad_output, _, iterations, eps, state, output, incoming, softmax = args
    grad = torch.autograd.grad(output, state, incoming, retain_graph=True)[0]
    return (softmax * (grad - (grad * softmax).sum(-1, keepdim=True))).to(grad_output.dtype)


def _ftrain_sinkhorn_bwd(args):
    from flash_train.flash_train_torch import mhc

    grad_output, m_init, iterations, eps, *_ = args
    return mhc.sinkhorn_bwd(grad_output=grad_output, m_init=m_init, num_iterations=iterations, eps=eps)


register(
    {
        "name": "sinkhorn_bwd",
        "precisions": ["bf16", "fp16", "fp32"],
        "dtypes": _DTYPES,
        "make_args": _sinkhorn_bwd_args,
        "baseline": {"name": "PyTorch backward (forward excluded)", "call": _sinkhorn_bwd_baseline},
        "ftrain": {"name": "flash_train.flash_train_torch.sinkhorn_bwd", "call": _ftrain_sinkhorn_bwd},
        "suites": {"standard": _SINKHORN_SUITES},
    }
)
