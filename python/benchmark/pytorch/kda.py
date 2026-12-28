# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Kimi Delta Attention: the layer's forward plus backward together (``kda``), and the
binding's forward and backward as separate entries (``kda_forward``, ``kda_backward``).

A shape tuple is (T, H): one sequence of T tokens with H heads; K = V = 128 and the Kimi K3 gate (A_log,
dt_bias, lower_bound -5, l2-normalized q and k) run throughout. The training entry times the
forward and the backward together, through ``torch.autograd.grad``; the binding's entries time each on its
own, the backward building its forward in ``make_args``.
"""

import math

import torch

from .registry import register

_SEED = 2026
_DTYPES = {"bf16": torch.bfloat16}
_HEAD_DIM = 128
_LOWER_BOUND = -5.0

_KDA_SUITES = [(4096, 12), (8192, 12), (8192, 24), (8192, 48), (16384, 24), (32768, 12)]


def _kda_args(shape, dtype):
    if len(shape) != 2 or min(shape) <= 0:
        raise ValueError("shape expects two positive dimensions")
    tokens, heads = shape
    generator = torch.Generator(device="cuda").manual_seed(_SEED)

    def randn(*sizes):
        return torch.randn(*sizes, device="cuda", generator=generator)

    q, k, v = ((randn(tokens, heads, _HEAD_DIM) * 0.3).to(dtype) for _ in range(3))
    g = (randn(tokens, heads, _HEAD_DIM) * 0.3).to(dtype)
    beta = randn(tokens, heads).sigmoid()
    a_log = torch.log(1.0 + 15.0 * torch.rand(heads, device="cuda", generator=generator))
    dt_bias = randn(heads * _HEAD_DIM) * 0.1
    d_o = randn(tokens, heads, _HEAD_DIM).to(dtype)
    return (q, k, v, g, beta, a_log, dt_bias, d_o)


def _forward_and_backward(call, args):
    leaves = [x.detach().requires_grad_(True) for x in args[:7]]
    q, k, v, g, beta, a_log, dt_bias = leaves
    o = call(q, k, v, g, beta, A_log=a_log, dt_bias=dt_bias)
    torch.autograd.grad(o, leaves, args[7].to(o.dtype))


# ----------------------------------------------------------------------------- the layer, forward + backward
def _ftrain_kda(args):
    # The library comes in at the call site: listing the registry needs no wheel.
    from flash_train.pytorch.kda import kimi_delta_attention

    _forward_and_backward(kimi_delta_attention, args)


def _baseline_kda(args):
    from flash_train.pytorch.kda import kda_chunked_reference

    _forward_and_backward(kda_chunked_reference, args)


register(
    {
        "name": "kda",
        "precisions": ["bf16"],
        "dtypes": _DTYPES,
        "make_args": _kda_args,
        "baseline": {"name": "PyTorch chunked KDA (fwd+bwd)", "call": _baseline_kda},
        "ftrain": {"name": "flash_train.pytorch.kimi_delta_attention (fwd+bwd)", "call": _ftrain_kda},
        "suites": {"standard": _KDA_SUITES},
    }
)


# ----------------------------------------------------------------------------- the binding's forward
def _kda_forward_args(shape, dtype):
    q, k, v, g, beta, a_log, dt_bias, _ = _kda_args(shape, dtype)
    return (q, k, v, g, beta.float(), a_log.float(), dt_bias.float(), 1.0 / math.sqrt(_HEAD_DIM))


def _ftrain_kda_forward(args):
    from flash_train.flash_train_torch.kda import kda_forward

    q, k, v, g, beta, a_log, dt_bias, scale = args
    return kda_forward(q, k, v, g, beta, a_log, dt_bias, None, scale, _LOWER_BOUND, True, True)


def _baseline_kda_forward(args):
    from flash_train.pytorch.kda import kda_chunked_reference

    q, k, v, g, beta, a_log, dt_bias, scale = args
    return kda_chunked_reference(q, k, v, g, beta, scale=scale, A_log=a_log, dt_bias=dt_bias, lower_bound=_LOWER_BOUND)


register(
    {
        "name": "kda_forward",
        "precisions": ["bf16"],
        "dtypes": _DTYPES,
        "make_args": _kda_forward_args,
        "baseline": {"name": "PyTorch chunked KDA (forward)", "call": _baseline_kda_forward},
        "ftrain": {"name": "flash_train.flash_train_torch.kda.kda_forward", "call": _ftrain_kda_forward},
        "suites": {"standard": _KDA_SUITES},
    }
)


# ----------------------------------------------------------------------------- the binding's backward
def _kda_backward_args(shape, dtype):
    from flash_train.flash_train_torch.kda import kda_forward

    q, k, v, g, beta, a_log, dt_bias, d_o = _kda_args(shape, dtype)
    beta32, a32, d32 = beta.float(), a_log.float(), dt_bias.float()
    saved = kda_forward(q, k, v, g, beta32, a32, d32, None, 1.0 / math.sqrt(_HEAD_DIM), _LOWER_BOUND, True, True)
    # o, q_rstd, k_rstd, aqk, akk: the backward reads the second through the fifth of the forward's returns.
    return (d_o, q, k, v, g, beta32, a32, d32, saved[1], saved[2], saved[3], saved[4])


def _ftrain_kda_backward(args):
    from flash_train.flash_train_torch.kda import kda_backward

    d_o, q, k, v, g, beta, a_log, dt_bias, q_rstd, k_rstd, aqk, akk = args
    return kda_backward(
        d_o,
        q,
        k,
        v,
        g,
        beta,
        a_log,
        dt_bias,
        None,
        q_rstd,
        k_rstd,
        aqk,
        akk,
        None,
        None,
        None,
        None,
        1.0 / math.sqrt(_HEAD_DIM),
        _LOWER_BOUND,
        True,
        True,
    )


register(
    {
        "name": "kda_backward",
        "precisions": ["bf16"],
        "dtypes": _DTYPES,
        "make_args": _kda_backward_args,
        "ftrain": {"name": "flash_train.flash_train_torch.kda.kda_backward", "call": _ftrain_kda_backward},
        "suites": {"standard": _KDA_SUITES},
    }
)
