# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Compare THD compressor rank-row ownership with the reference."""

import pytest
import torch

from flash_train.torch import DSA

pytestmark = pytest.mark.skipif(
    torch.version.hip is None or not torch.cuda.is_available(),
    reason="no visible HCU device",
)



@pytest.mark.parametrize(
    ("rows", "ratio", "halo", "prefix"),
    [(8, 2, 2, (0, 16)), (7, 2, 2, (0, 0, 3, 10, 14)), (11, 4, 4, (0, 3, 3, 16, 22))],
)
def test_rank_rows_match_complete_group_owners(rows, ratio, halo, prefix):
    cp_size = 2
    capacity = (rows + halo) // ratio + 2
    sequences = list(zip(prefix, prefix[1:]))
    groups = [
        (seq, first)
        for seq, (begin, end) in enumerate(sequences)
        for first in range(begin, end - ratio + 1, ratio)
    ]
    counts = [0]
    for begin, end in sequences:
        counts.append(counts[-1] + (end - begin) // ratio)
    expected = [-1] * (len(groups) + 3)
    for owner in range(cp_size):
        start, stop = owner * rows, (owner + 1) * rows
        visible = [
            (group, first) for group, (seq, first) in enumerate(groups)
            if sequences[seq][1] > start and sequences[seq][0] < stop
            and start - halo <= first and first + ratio <= stop
        ]
        for slot, (group, first) in enumerate(visible):
            if first + ratio > start:
                expected[group] = owner * capacity + slot
    output = torch.empty(len(expected), dtype=torch.int32, device="cuda")
    cu_seqlens = torch.tensor(prefix, dtype=torch.int32, device="cuda")
    cu_seqlens_comp = torch.tensor(counts, dtype=torch.int32, device="cuda")
    DSA.compressor_rank_row(
        cu_seqlens, cu_seqlens_comp, output, len(prefix) - 1, rows,
        cp_size, ratio, halo, capacity, len(expected), None,
    )
    torch.testing.assert_close(output.cpu(), torch.tensor(expected, dtype=torch.int32), rtol=0, atol=0)


def test_compressor_rank_row_launch_uses_caller_prefix():
    cu = torch.tensor([0, 0, 3, 11, 11, 17], dtype=torch.int64, device="cuda")
    cu_comp = torch.tensor([0, 0, 1, 5, 5, 8], dtype=torch.int32, device="cuda")
    # Each rank holds five groups. The first groups in ranks 1 and 2 use halo
    # tokens, and the explicit sequence-major capacity extends past 8 groups.
    expected = torch.tensor([0, 1, 5, 6, 7, 10, 11, 12, -1, -1, -1], dtype=torch.int32)
    storage = torch.full((expected.numel() + 2,), -99, dtype=torch.int32, device="cuda")
    rank_rows = storage[1:-1]
    current_stream = torch.cuda.current_stream()
    work_stream = torch.cuda.Stream()
    work_stream.wait_stream(current_stream)
    result = DSA.compressor_rank_row(
        cu, cu_comp, rank_rows, 5, 6, 3, 2, 1, 5, rank_rows.numel(), work_stream.cuda_stream,
    )
    current_stream.wait_stream(work_stream)
    assert result is None
    torch.testing.assert_close(rank_rows.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(storage[[0, -1]].cpu(), torch.tensor([-99, -99], dtype=torch.int32), rtol=0, atol=0)


def test_rank_rows_graph_replay_uses_device_prefixes():
    prefix = torch.tensor([0, 9, 16], dtype=torch.int32, device="cuda")
    compact = torch.tensor([0, 4, 7], dtype=torch.int32, device="cuda")

    def run():
        output = torch.empty(8, dtype=torch.int32, device="cuda")
        DSA.compressor_rank_row(prefix, compact, output, 2, 8, 2, 2, 2, 5, 8, None)
        return (output,)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = run()
    prefix.copy_(torch.tensor([0, 13, 16], dtype=prefix.dtype, device="cuda"))
    compact.copy_(torch.tensor([0, 6, 7], dtype=torch.int32, device="cuda"))
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph.replay()
        for got, expected in zip(captured, run(), strict=True):
            torch.testing.assert_close(got, expected, rtol=0, atol=0)
