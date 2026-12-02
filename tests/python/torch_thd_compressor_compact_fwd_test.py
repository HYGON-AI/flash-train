# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Compare THD compressor compaction and metadata with the Torch reference."""

from itertools import accumulate

import pytest
import torch

from flash_train.torch import DSA

pytestmark = pytest.mark.skipif(
    torch.version.hip is None or not torch.cuda.is_available(),
    reason="no visible HCU device",
)



def _compressor_reference(hidden, halo, prefix, rank, ratio, lookback, capacity):
    """Gather the complete groups visible within this rank and its input halo."""
    local_rows = hidden.shape[0]
    sequences = list(zip(prefix, prefix[1:]))
    all_groups = [
        (seq, group)
        for seq, (start, stop) in enumerate(sequences)
        for group in range((stop - start) // ratio)
    ]

    def rank_groups(owner):
        start = owner * local_rows
        stop = start + local_rows
        return [
            (seq, group)
            for seq, group in all_groups
            if sequences[seq][0] < stop
            and sequences[seq][1] > start
            and start - lookback <= sequences[seq][0] + group * ratio
            and sequences[seq][0] + (group + 1) * ratio <= stop
        ]

    groups = rank_groups(rank)
    assert len(groups) <= capacity
    compact_start = rank * local_rows - halo.shape[0]
    sources = [
        prefix[seq] + group * ratio + token - compact_start
        for seq, group in groups
        for token in range(ratio)
    ]
    padding = capacity - len(groups)
    sources = torch.tensor(sources + [0] * (padding * ratio), device=hidden.device)
    compact = torch.cat((halo, hidden)).index_select(0, sources)
    tokens = torch.arange(capacity * ratio, device=hidden.device)
    compact = compact.masked_fill((tokens >= len(groups) * ratio)[:, None, None], 0)

    group_ids = [group for _, group in groups] + [-1] * padding
    positions = [group * ratio for _, group in groups] + [0] * padding
    counts = [0] * len(sequences)
    for seq, _ in groups:
        counts[seq] += 1
    group_prefix = list(accumulate(counts, initial=0))
    global_prefix = list(accumulate(((end - start) // ratio for start, end in sequences), initial=0))
    metadata = (
        group_ids,
        positions,
        [p * ratio for p in group_prefix],
        group_prefix,
        global_prefix,
    )
    return (compact, *(torch.tensor(values, dtype=torch.int32) for values in metadata))


@pytest.mark.parametrize(
    ("ratio", "lookback", "rows", "rank", "prefix", "dtype"),
    [
        (1, 1, 14, 1, (0, 0, 3, 19, 19, 28, 49), torch.bfloat16),
        (2, 2, 14, 1, (0, 0, 3, 19, 19, 28, 49), torch.float16),
        (4, 8, 14, 3, (0, 0, 3, 19, 19, 28, 49), torch.float32),
        (128, 128, 256, 1, (0, 5, 300, 300, 584, 1000), torch.bfloat16),
        (2, 2, 14, 3, (0, 3, 3), torch.bfloat16),
    ],
)
def test_compact_forward_matches_reference(ratio, lookback, rows, rank, prefix, dtype):
    cp_size = 4
    capacity = (rows + lookback + ratio - 1) // ratio + 3
    generator = torch.Generator(device="cuda").manual_seed(31)
    # Strided source views still produce contiguous compact output.
    hidden = torch.randn((rows, 17, 2), device="cuda", generator=generator).to(dtype).transpose(1, 2)
    halo = torch.randn((lookback, 17, 2), device="cuda", generator=generator).to(dtype).transpose(1, 2)
    reference = _compressor_reference(hidden, halo, prefix, rank, ratio, lookback, capacity)
    actual = DSA.CompressorInputCompact.apply(
        hidden, halo, torch.tensor(prefix, dtype=torch.int32, device="cuda"),
        rank * rows, ratio, lookback, capacity, cp_size,
    )
    for got, expected in zip(actual[:6], reference, strict=True):
        torch.testing.assert_close(got.cpu(), expected.cpu(), rtol=0, atol=0)


def test_compact_forward_writes_preallocated_buffers():
    cu = torch.tensor([0, 0, 3, 11, 11, 17], dtype=torch.int32, device="cuda")
    n_seq, global_start, l_local = 5, 6, 6
    ratio, d_comp, d_window, compact_len, row_width = 2, 1, 3, 10, 5
    hidden = torch.arange(l_local * row_width, dtype=torch.float32).reshape(l_local, row_width)
    halo = torch.arange(-d_window * row_width, 0, dtype=torch.float32).reshape(d_window, row_width)
    compact = torch.full((compact_len, row_width), -99.0, device="cuda")
    groups = torch.full((compact_len // ratio,), -99, dtype=torch.int32, device="cuda")
    positions = torch.full_like(groups, -99)
    local_cu, local_cu_comp, global_cu_comp = (torch.full_like(cu, -99) for _ in range(3))

    result = DSA.compressor_input_compact_fwd(
        hidden.cuda(), halo.cuda(), compact, cu, groups, positions, local_cu, local_cu_comp,
        global_cu_comp, n_seq, global_start, l_local, ratio, d_comp, d_window, compact_len,
        row_width, torch.cuda.current_stream(),
    )
    assert result is None
    expected_compact = torch.zeros((compact_len, row_width))
    expected_compact[0] = halo[-1]
    expected_compact[1:6] = hidden[:5]
    torch.testing.assert_close(compact.cpu(), expected_compact, rtol=0, atol=0)
    for actual, expected in (
        (groups, [1, 2, 3, -1, -1]),
        (positions, [2, 4, 6, 0, 0]),
        (local_cu, [0, 0, 0, 6, 6, 6]),
        (local_cu_comp, [0, 0, 0, 3, 3, 3]),
        (global_cu_comp, [0, 0, 1, 5, 5, 8]),
    ):
        torch.testing.assert_close(actual.cpu(), torch.tensor(expected, dtype=torch.int32), rtol=0, atol=0)


def test_compact_forward_graph_replay_uses_device_prefix():
    hidden = torch.arange(24, device="cuda", dtype=torch.float32).reshape(8, 1, 3)
    halo = torch.ones((2, 1, 3), device="cuda")
    prefix = torch.tensor([0, 9, 16], dtype=torch.int32, device="cuda")

    def run():
        return DSA.CompressorInputCompact.apply(hidden, halo, prefix, 8, 2, 2, 5, 2)

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = run()
    prefix.copy_(torch.tensor([0, 13, 16], dtype=prefix.dtype, device="cuda"))
    hidden.add_(10)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph.replay()
        for got, expected in zip(captured, run(), strict=True):
            torch.testing.assert_close(got, expected, rtol=0, atol=0)
        assert captured[3].tolist() == [0, 6, 8]
