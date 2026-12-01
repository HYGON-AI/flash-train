# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import torch

from . import register
from .thd_compressor_compact_fwd import _compressor_shapes, _float_dtypes, _layout, _local_groups, _random


def _compressor_args(shape, dtype):
    p = _layout(shape, dtype)
    p["grad"] = _random(p, 2 * p["capacity"])
    return p


def _compressor_bwd_ref(p):
    rows, cu = p["rows"], p["cu"]
    first, local, _ = _local_groups(p)
    dest = torch.arange(rows + 2, device=cu.device, dtype=torch.int32) + rows - 2
    segment = torch.searchsorted(cu[1:], dest, right=True).clamp_max(p["sequences"] - 1)
    offset = dest - cu[segment] - 2 * first[segment]
    row = 2 * local[segment] + offset
    valid = (dest >= cu[segment]) & (offset >= 0) & (row < 2 * local[segment + 1])
    grad = p["grad"].index_select(0, row.long().clamp(0, p["grad"].size(0) - 1))
    grad = grad.masked_fill(~valid[:, None], 0)
    return grad[2:], grad[:2]


def _compact_bwd(p):
    from flash_train.torch import DSA

    rows, width, grad = p["rows"], p["width"], p["grad"]
    out = grad.new_empty((rows, width)), grad.new_empty((2, width))
    DSA.launch_compressor_input_compact_backward(grad, p["cu"], rows, 2, 1, out=out)
    return out


_dtypes = _float_dtypes
_cases = _compressor_shapes

register({
    "name": "thd_compressor_compact_bwd",
    "precisions": list(_dtypes),
    "dtypes": _dtypes,
    "make_args": _compressor_args,
    "baseline": {"name": "PyTorch composition", "call": _compressor_bwd_ref},
    "ftrain": {"name": "flash_train.torch.DSA.launch_compressor_input_compact_backward", "call": _compact_bwd},
    "suites": {"standard": _cases, "standard_v1": _cases},
    "tolerances": {
        "bf16": (0.05, 0.005),
        "fp16": (0.02, 0.002),
        "fp32": (0.0002, 2e-05),
    },
})
