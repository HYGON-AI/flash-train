# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import torch

from . import register


def _layout(shape, dtype):
    if len(shape) != 3:
        raise ValueError("expected rows,width,sequences")
    rows, width, sequences = shape
    if min(shape) <= 0 or sequences > 2 * rows:
        raise ValueError("invalid THD layout shape")
    cu = (torch.arange(sequences + 1, device="cuda") * (2 * rows) // sequences).to(torch.int32)
    return dict(rows=rows, width=width, sequences=sequences, cu=cu, dtype=dtype,
                capacity=rows // 2 + 2)


def _random(p, rows):
    return torch.rand(
        (rows, p["width"]), device="cuda", dtype=p["dtype"],
        generator=torch.Generator(device="cuda").manual_seed(2026),
    )


def _compressor_args(shape, dtype):
    p = _layout(shape, dtype)
    p.update(hidden=_random(p, p["rows"]), halo=_random(p, 2))
    return p


def _prefix(counts):
    return torch.cat((counts.new_zeros((1,)), counts.cumsum(0).to(torch.int32)))


def _local_groups(p):
    cu, rows = p["cu"], p["rows"]
    start, end = cu[:-1], cu[1:]
    stop = end.clamp_max(2 * rows)
    first = ((rows - start).clamp_min(0) // 2)
    count = torch.where(stop > torch.maximum(start, torch.full_like(start, rows)),
                        ((stop - start) // 2 - first).clamp_min(0), 0)
    return first, _prefix(count), _prefix((end - start) // 2)


def _group_rows(p):
    first, local, global_comp = _local_groups(p)
    rows, cu, capacity = p["rows"], p["cu"], p["capacity"]
    group = torch.arange(capacity, device=cu.device, dtype=torch.int32)
    segment = torch.searchsorted(local[1:], group, right=True).clamp_max(p["sequences"] - 1)
    seq_group = group - local[segment] + first[segment]
    token = cu[segment] + 2 * seq_group
    valid = group < local[-1]
    token_rows = torch.stack((token, token + 1), dim=1).flatten()
    return token_rows - rows + 2, valid, seq_group, local, global_comp


def _compressor_fwd_ref(p):
    indices, valid, seq_group, local_comp, global_comp = _group_rows(p)
    combined = torch.cat((p["halo"], p["hidden"]))
    compact = combined.index_select(0, indices.long().clamp(0, combined.size(0) - 1))
    compact = compact.masked_fill(~valid.repeat_interleave(2)[:, None], 0)
    return (compact, torch.where(valid, seq_group, -1), torch.where(valid, 2 * seq_group, 0),
            2 * local_comp, local_comp, global_comp)


def _compact_fwd(p):
    from flash_train.torch import DSA

    cap, rows, cu = p["capacity"], p["rows"], p["cu"]
    compact = torch.empty((2 * cap, p["width"]), device=cu.device, dtype=p["dtype"])
    groups, positions = (torch.empty((cap,), dtype=cu.dtype, device=cu.device) for _ in range(2))
    prefixes = tuple(torch.empty_like(cu) for _ in range(3))
    DSA.compressor_input_compact_fwd(
        p["hidden"], p["halo"], compact, cu, groups, positions, *prefixes,
        p["sequences"], rows, rows, 2, 1, 2, 2 * cap, p["width"], None,
    )
    return compact, groups, positions, *prefixes


_float_dtypes = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
_compressor_shapes = [(513, 128, 1), (4096, 4096, 1), (4096, 512, 64), (16384, 4096, 1)]
_dtypes = _float_dtypes
_cases = _compressor_shapes

register({
    "name": "thd_compressor_compact_fwd",
    "precisions": list(_dtypes),
    "dtypes": _dtypes,
    "make_args": _compressor_args,
    "baseline": {"name": "PyTorch composition", "call": _compressor_fwd_ref},
    "ftrain": {"name": "flash_train.torch.DSA.compressor_input_compact_fwd", "call": _compact_fwd},
    "suites": {"standard": _cases, "standard_v1": _cases},
    # These tolerances apply to the compacted hidden states. Compare integer metadata exactly.
    "tolerances": {
        "bf16": (0.05, 0.005),
        "fp16": (0.02, 0.002),
        "fp32": (0.0002, 2e-05),
    },
})
