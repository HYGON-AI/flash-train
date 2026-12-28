# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""The Gated Delta Net and GDN2 operators of the torch binding: gdn_forward, gdn_backward, gdn2_forward and
gdn2_backward.

A shape tuple is (S, H, HV, K): the sequence length, the q/k heads, the value heads (a multiple of H) and the
head dim, V being K. The states run K = V 64 and 128, the sequences 512 to 8192 and the heads 1 to 16. In the
BHLD layout q and k are (1, S, H, K) and v (1, S, HV, K); the log decay g and GDN's beta stay FP32 as (1, S,
HV), GDN2's b and w as (1, S, HV, K) and (1, S, HV, V), whatever the activations' precision.

The shapes follow the KDA suite at the FLA head counts, and the small, well-conditioned draws (small q and
k, beta of [0.5, 1], a log decay of [-0.5, 0]) keep the recurrence stable.
"""

import torch

from .registry import register

_SEED = 2026
_DTYPES = {"bf16": torch.bfloat16, "fp32": torch.float32}

# K = V 64 and 128, sequences 512 to 8192, heads 1 to 16.
_GDN_SUITES = [
    (512, 1, 2, 64),
    (1024, 2, 8, 64),
    (2048, 4, 8, 64),
    (4096, 8, 16, 64),
    (8192, 2, 2, 64),
    (512, 1, 2, 128),
    (1024, 2, 8, 128),
    (2048, 4, 8, 128),
    (4096, 8, 16, 128),
    (8192, 2, 2, 128),
]


def _generator():
    return torch.Generator(device="cuda").manual_seed(_SEED)


def _rand(shape, dtype, generator):
    return (torch.rand(shape, device="cuda", generator=generator) * 2 - 1).to(dtype)


def _check(shape, dimensions=4):
    if len(shape) != dimensions or min(shape) <= 0:
        raise ValueError(f"shape expects {dimensions} positive dimensions")
    if shape[2] % shape[1] != 0:
        raise ValueError("the value heads must be a multiple of the q/k heads")


# ----------------------------------------------------------------------------- gdn
def _gdn_args(shape, dtype):
    _check(shape)
    length, heads, value_heads, head_dim = shape
    generator = _generator()
    q = _rand((1, length, heads, head_dim), dtype, generator) * 0.25
    k = _rand((1, length, heads, head_dim), dtype, generator) * 0.25
    v = _rand((1, length, value_heads, head_dim), dtype, generator)
    g = _rand((1, length, value_heads), torch.float32, generator) * 0.25 - 0.5
    beta = (_rand((1, length, value_heads), torch.float32, generator) + 1) * 0.5
    return (q, k, v, g, beta)


def _ftrain_gdn_forward(args):
    from flash_train.flash_train_torch import gdn

    q, k, v, g, beta = args
    return gdn.gdn_forward(q=q, k=k, v=v, g=g, beta=beta)


register(
    {
        "name": "gdn_forward",
        "precisions": ["bf16", "fp32"],
        "dtypes": _DTYPES,
        "make_args": _gdn_args,
        "ftrain": {"name": "flash_train.flash_train_torch.gdn.gdn_forward", "call": _ftrain_gdn_forward},
        "suites": {"standard": _GDN_SUITES},
    }
)


def _gdn_backward_args(shape, dtype):
    q, k, v, g, beta = _gdn_args(shape, dtype)
    do = _rand((1, shape[0], shape[2], shape[3]), torch.float32, _generator())
    return (q, k, v, g, beta, do)


def _ftrain_gdn_backward(args):
    from flash_train.flash_train_torch import gdn

    q, k, v, g, beta, do = args
    return gdn.gdn_backward(q=q, k=k, v=v, g=g, beta=beta, do=do)


register(
    {
        "name": "gdn_backward",
        "precisions": ["bf16", "fp32"],
        "dtypes": _DTYPES,
        "make_args": _gdn_backward_args,
        "ftrain": {"name": "flash_train.flash_train_torch.gdn.gdn_backward", "call": _ftrain_gdn_backward},
        "suites": {"standard": _GDN_SUITES},
    }
)


# ----------------------------------------------------------------------------- gdn2
def _gdn2_args(shape, dtype):
    _check(shape)
    length, heads, value_heads, head_dim = shape
    generator = _generator()
    q = _rand((1, length, heads, head_dim), dtype, generator) * 0.25
    k = _rand((1, length, heads, head_dim), dtype, generator) * 0.25
    v = _rand((1, length, value_heads, head_dim), dtype, generator)
    g = _rand((1, length, value_heads, head_dim), torch.float32, generator) * 0.25 - 0.5
    b = (_rand((1, length, value_heads, head_dim), torch.float32, generator) + 1) * 0.5
    w = (_rand((1, length, value_heads, head_dim), torch.float32, generator) + 1) * 0.5
    return (q, k, v, g, b, w)


def _ftrain_gdn2_forward(args):
    from flash_train.flash_train_torch import gdn

    q, k, v, g, b, w = args
    return gdn.gdn2_forward(q=q, k=k, v=v, g=g, b=b, w=w)


register(
    {
        "name": "gdn2_forward",
        "precisions": ["bf16", "fp32"],
        "dtypes": _DTYPES,
        "make_args": _gdn2_args,
        "ftrain": {"name": "flash_train.flash_train_torch.gdn.gdn2_forward", "call": _ftrain_gdn2_forward},
        "suites": {"standard": _GDN_SUITES},
    }
)


def _gdn2_backward_args(shape, dtype):
    q, k, v, g, b, w = _gdn2_args(shape, dtype)
    do = _rand((1, shape[0], shape[2], shape[3]), torch.float32, _generator())
    return (q, k, v, g, b, w, do)


def _ftrain_gdn2_backward(args):
    from flash_train.flash_train_torch import gdn

    q, k, v, g, b, w, do = args
    return gdn.gdn2_backward(q=q, k=k, v=v, g=g, b=b, w=w, do=do)


register(
    {
        "name": "gdn2_backward",
        "precisions": ["bf16", "fp32"],
        "dtypes": _DTYPES,
        "make_args": _gdn2_backward_args,
        "ftrain": {"name": "flash_train.flash_train_torch.gdn.gdn2_backward", "call": _ftrain_gdn2_backward},
        "suites": {"standard": _GDN_SUITES},
    }
)
