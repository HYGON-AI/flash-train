# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Compare THD attention indices with a reference and check caller-owned outputs."""

from itertools import accumulate

import pytest
import torch

from flash_train.torch import DSA

pytestmark = pytest.mark.skipif(
    torch.version.hip is None or not torch.cuda.is_available(),
    reason="no visible HCU device",
)



def _sequence_at(prefix, row):
    return next(
        (seq for seq, (start, end) in enumerate(zip(prefix, prefix[1:])) if start <= row < end),
        None,
    )


@pytest.mark.parametrize(
    ("ratio", "rank", "dtype"),
    [
        (1, 0, torch.int32),
        (2, 0, torch.int64),
        (1, 5, torch.int64),
        (2, 5, torch.int32),
        (1, 15, torch.int32),
        (2, 15, torch.int64),
        (0, 5, torch.int32),
    ],
)
def test_csa2_attention_indices(ratio, rank, dtype):
    """CP16 training geometry with physical r1/r2 compressed IDs and logical padding."""
    real_lengths = (900, 1500, 700, 400, 43)
    padded_lengths = [(length + 127) // 128 * 128 for length in real_lengths]
    padded = list(accumulate(padded_lengths, initial=0))
    real = list(accumulate(real_lengths, initial=0))
    rows, halo, window, alignment = 256, 128, 128, 128
    width = 512 if ratio else 0
    capacity = 4096 // ratio if ratio else 0
    start = rank * rows
    compressed = selected = None
    if ratio:
        compressed = list(accumulate((length // ratio for length in padded_lengths), initial=0))
        generator = torch.Generator().manual_seed(22)
        selected = torch.randint(capacity, (rows, width), generator=generator, dtype=torch.int32)
    padded_width = (window + width + alignment - 1) // alignment * alignment
    expected = torch.full((rows, padded_width), -1, dtype=torch.int32)
    expected_window = torch.full((rows, window), -1, dtype=torch.int32)
    lengths = torch.zeros(rows, dtype=torch.int32)
    padding = torch.ones(rows, dtype=torch.bool)
    for row in range(rows):
        query = start + row
        seq = _sequence_at(padded, query)
        if seq is None or query - padded[seq] >= real_lengths[seq]:
            continue
        padding[row] = False
        local_keys = [
            key - start + halo for key in range(max(query - window + 1, padded[seq]), query + 1)
        ]
        expected_window[row, : len(local_keys)] = torch.tensor(local_keys)
        if ratio:
            seq_start = compressed[seq]
            visible_end = min(compressed[seq + 1], seq_start + (query - padded[seq] + 1) // ratio)
            selected[row, :5] = torch.tensor([seq_start, -1, seq_start - 1, visible_end, seq_start])
            local_keys += [
                halo + rows + key
                for key in selected[row].tolist()
                if seq_start <= key < visible_end and key < capacity
            ]
        lengths[row] = len(local_keys)
        expected[row, : len(local_keys)] = torch.tensor(local_keys)

    window_out = torch.full((rows, window), -99, dtype=torch.int32, device="cuda")
    compressed_prefix = (
        None if compressed is None else torch.tensor(compressed, dtype=dtype, device="cuda")
    )
    ids, counts, physical, pad = DSA.build_attention_indices(
        torch.tensor(padded, dtype=dtype, device="cuda"),
        start, rows, halo, window, ratio, width,
        None if selected is None else selected.cuda(),
        cu_seqlens_compressed=compressed_prefix,
        compressed_rows=capacity,
        compressed_is_sequence_major=True,
        cu_seqlens_unpadded=torch.tensor(real, dtype=dtype, device="cuda"),
        output_alignment=alignment,
        compressed_topk_is_physical=True,
        mask_padding_rows=True,
        window_indices_out=window_out,
    )
    assert physical is None
    for got, ref in zip(
        (ids, counts, pad, window_out), (expected, lengths, padding, expected_window), strict=True
    ):
        torch.testing.assert_close(got.cpu(), ref, rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["selected", "all_visible", "indexer_loss"])
def test_attention_indices_rank_major_modes(mode):
    """Rank-major remapping, legacy placeholders and masks in each index mode."""
    prefix, compressed_prefix = [0, 5, 9], [0, 2, 4]
    real_prefix = [0, 4, 5]
    mapping = [4, -1, 0, 7]
    rank_start, rows, halo, window, width = 4, 8, 4, 3, 3
    capacity = 6
    base = rows + halo
    selection = [1, 0, 2]
    expected = torch.full((rows, 8), -1, dtype=torch.int32)
    expected_lengths = torch.zeros(rows, dtype=torch.int32)
    expected_physical = torch.full((rows, width), -1, dtype=torch.int32)
    expected_window = torch.full((rows, window), -1, dtype=torch.int32)
    expected_padding = torch.ones(rows, dtype=torch.bool)
    for row in range(rows):
        query = rank_start + row
        seq = _sequence_at(prefix, query)
        if seq is None:
            if mode != "indexer_loss":
                expected[row, 0] = 0
                expected_lengths[row] = 1
            continue
        expected_padding[row] = query - prefix[seq] >= real_prefix[seq + 1] - real_prefix[seq]
        local = [
            key - rank_start + halo for key in range(max(prefix[seq], query - window + 1), query + 1)
        ]
        expected_window[row, : len(local)] = torch.tensor(local)
        comp_start, comp_stop = compressed_prefix[seq : seq + 2]
        comp_count = min(comp_stop - comp_start, (query - prefix[seq] + 1) // 2, width)
        candidates = range(comp_count) if mode == "all_visible" else selection
        physical = [
            mapping[comp_start + key] if comp_start + key < comp_stop else -1 for key in candidates
        ]
        physical = [idx if 0 <= idx < capacity else -1 for idx in physical]
        compressed = [base + idx if idx >= 0 else -1 for idx in physical]
        if mode == "indexer_loss":
            expected_physical[row] = torch.tensor(physical)
            merged = compressed + local
        else:
            if mode == "selected":
                compressed = [idx for idx in compressed if idx >= 0]
            merged = local + compressed
            expected_lengths[row] = len(merged)
        expected[row, : len(merged)] = torch.tensor(merged)

    window_out = torch.empty((rows, window), dtype=torch.int32, device="cuda")
    selected = (
        None
        if mode == "all_visible"
        else torch.tensor([selection], device="cuda", dtype=torch.int32).expand(rows, -1)
    )
    ids, lengths, physical, pad = DSA.build_attention_indices(
        torch.tensor(prefix, device="cuda", dtype=torch.int32), rank_start, rows, halo, window, 2, width,
        selected,
        cu_seqlens_compressed=torch.tensor(compressed_prefix, device="cuda", dtype=torch.int64),
        seq_to_rank_row=torch.tensor(mapping, device="cuda", dtype=torch.int32),
        cu_seqlens_unpadded=torch.tensor(real_prefix, device="cuda", dtype=torch.int32),
        for_indexer_loss=mode == "indexer_loss",
        compressed_rows=capacity,
        output_alignment=8,
        window_indices_out=window_out,
    )
    torch.testing.assert_close(pad.cpu(), expected_padding, rtol=0, atol=0)
    torch.testing.assert_close(ids.cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(window_out.cpu(), expected_window, rtol=0, atol=0)
    if mode == "indexer_loss":
        assert lengths is None
        torch.testing.assert_close(physical.cpu(), expected_physical, rtol=0, atol=0)
    else:
        assert physical is None
        torch.testing.assert_close(lengths.cpu(), expected_lengths, rtol=0, atol=0)


@pytest.mark.parametrize("index_mode", [0, 1, 2], ids=["selected", "all-visible", "indexer-loss"])
def test_build_attention_indices_launch_uses_mode_and_caller_buffers(index_mode):
    cu = torch.tensor([0, 5, 9], dtype=torch.int64, device="cuda")
    cu_unpadded = torch.tensor([0, 4, 8], dtype=torch.int32, device="cuda")
    cu_comp = torch.tensor([0, 2, 4], dtype=torch.int32, device="cuda")
    l_local, window_size, compressed_width, total_width = 5, 3, 2, 8
    indexer_topk_values = [[-99]] if index_mode == 1 else [[2, 3]] * l_local
    indexer_topk = torch.tensor(indexer_topk_values, dtype=torch.int32, device="cuda")
    indices = torch.full((l_local, total_width), -99, dtype=torch.int32, device="cuda")
    lengths = torch.full((1 if index_mode == 2 else l_local,), -99, dtype=torch.int32, device="cuda")
    physical_shape = (l_local, compressed_width) if index_mode == 2 else (1, 1)
    physical_rows = torch.full(physical_shape, -99, dtype=torch.int32, device="cuda")
    padding = torch.full((l_local,), 255, dtype=torch.uint8, device="cuda")
    window = torch.full((l_local, window_size), -99, dtype=torch.int32, device="cuda")

    result = DSA.build_attention_indices_launch(
        cu, cu_unpadded, cu_comp, indexer_topk, torch.tensor([-99], dtype=torch.int32, device="cuda"), indices, lengths,
        physical_rows, padding, window, 2, 4, l_local, 2, window_size, 2, compressed_width,
        3, 7, 11, total_width, index_mode, True, True, True, True, True,
        l_local * (128 if index_mode else 1), None,
    )
    assert result is None

    torch.testing.assert_close(padding.cpu(), torch.tensor([1, 0, 0, 0, 0], dtype=torch.uint8), rtol=0, atol=0)
    expected_window = [[-1, -1, -1], [3, -1, -1], [3, 4, -1], [3, 4, 5], [4, 5, 6]]
    torch.testing.assert_close(window.cpu(), torch.tensor(expected_window, dtype=torch.int32), rtol=0, atol=0)
    if index_mode == 2:
        expected_indices = [[], [-1, -1, 3], [13, -1, 3, 4], [13, -1, 3, 4, 5], [13, -1, 4, 5, 6]]
        expected_physical = [[-1, -1], [-1, -1], [2, -1], [2, -1], [2, -1]]
        torch.testing.assert_close(lengths.cpu(), torch.tensor([-99], dtype=torch.int32), rtol=0, atol=0)
        torch.testing.assert_close(
            physical_rows.cpu(), torch.tensor(expected_physical, dtype=torch.int32), rtol=0, atol=0
        )
    else:
        expected_indices = [[], [3], [3, 4, 13], [3, 4, 5, 13], [4, 5, 6, 13]]
        tail_length = 5 if index_mode == 1 else 4
        torch.testing.assert_close(
            lengths.cpu(), torch.tensor([0, 1, 3, 4, tail_length], dtype=torch.int32), rtol=0, atol=0
        )
        torch.testing.assert_close(physical_rows.cpu(), torch.tensor([[-99]], dtype=torch.int32), rtol=0, atol=0)
    expected_indices = [row + [-1] * (total_width - len(row)) for row in expected_indices]
    torch.testing.assert_close(indices.cpu(), torch.tensor(expected_indices, dtype=torch.int32), rtol=0, atol=0)


def test_attention_indices_graph_replay_uses_device_prefix():
    prefix = torch.tensor([0, 9, 16], dtype=torch.int32, device="cuda")

    def run():
        indices, lengths, _, _ = DSA.build_attention_indices(prefix, 8, 8, 2, 3, 0, 0)
        return indices, lengths

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = run()
    prefix.copy_(torch.tensor([0, 13, 16], dtype=prefix.dtype, device="cuda"))
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph.replay()
        for got, expected in zip(captured, run(), strict=True):
            torch.testing.assert_close(got, expected, rtol=0, atol=0)
        assert captured[-1][1].item() == 3
