# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import torch

from . import register
from .thd_compressor_compact_fwd import _layout, _prefix


def _rank_args(shape, dtype):
    p = _layout(shape, dtype)
    p["compressed"] = _prefix((p["cu"][1:] - p["cu"][:-1]) // 2)
    p["out"] = torch.empty((p["width"],), dtype=torch.int32, device="cuda")
    return p


def _rank_ref(p):
    cu, comp, rows = p["cu"], p["compressed"], p["rows"]
    i = torch.arange(p["width"], dtype=torch.int32, device=cu.device)
    seq = torch.searchsorted(comp[1:], i, right=True).clamp_max(p["sequences"] - 1)
    tail = cu[seq] + 2 * (i - comp[seq]) + 1
    owner = (tail // rows).clamp(0, 1)
    first_seq = torch.searchsorted(cu[1:], owner * rows, right=True).clamp_max(p["sequences"] - 1)
    first_group = (owner * rows - cu[first_seq]).clamp_min(0) // 2
    local = i - comp[first_seq] - first_group
    mapped = owner * p["capacity"] + local
    return torch.where((i < comp[-1]) & (local >= 0) & (local < p["capacity"]), mapped, -1)


def _rank_rows(p):
    from flash_train.torch import DSA

    out = p["out"]
    DSA.compressor_rank_row(p["cu"], p["compressed"], out, p["sequences"],
                            p["rows"], 2, 2, 1, p["capacity"], out.numel(), None)
    return out


_dtypes = {"int32": torch.int32}
_cases = [(513, 514, 3), (4096, 4096, 1), (8192, 8192, 64)]

register({
    "name": "thd_compressor_rank_row",
    "precisions": list(_dtypes),
    "dtypes": _dtypes,
    "make_args": _rank_args,
    "baseline": {"name": "PyTorch composition", "call": _rank_ref},
    "ftrain": {"name": "flash_train.torch.DSA.compressor_rank_row", "call": _rank_rows},
    "suites": {"standard": _cases, "standard_v1": _cases},
    "tolerances": {precision: (0, 0) for precision in _dtypes},
})
