# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import torch

from . import register
from .thd_compressor_compact_fwd import _layout


def _attention_args(shape, dtype):
    p = _layout(shape, dtype)
    p["cu"] = p["cu"].to(dtype)
    return p


def _attention_ref(p):
    cu, rows, window = p["cu"], p["rows"], p["width"]
    pos = torch.arange(rows, device=cu.device, dtype=torch.int32) + rows
    seq = torch.searchsorted(cu[1:], pos, right=True)
    first = torch.maximum(cu[seq], pos - window + 1)
    size = pos - first + 1
    column = torch.arange(window, device=cu.device, dtype=torch.int32)
    index = first[:, None] + column - rows + window - 1
    return torch.where(column < size[:, None], index, -1).int(), size.int()


def _attention_indices(p):
    from flash_train.torch import DSA

    result = DSA.build_attention_indices(p["cu"], p["rows"], p["rows"], p["width"] - 1, p["width"], 0, 0,
                                         compressed_is_sequence_major=True)
    return tuple(result[:2])


_dtypes = {"int32": torch.int32, "int64": torch.int64}
_cases = [(513, 128, 3), (4096, 128, 64), (16384, 128, 1)]

register({
    "name": "thd_attention_indices",
    "precisions": list(_dtypes),
    "dtypes": _dtypes,
    "make_args": _attention_args,
    "baseline": {"name": "PyTorch composition", "call": _attention_ref},
    "ftrain": {"name": "flash_train.torch.DSA.build_attention_indices", "call": _attention_indices},
    "suites": {"standard": _cases, "standard_v1": _cases},
    "tolerances": {precision: (0, 0) for precision in _dtypes},
})
