# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""API behaviour of the THD attention candidate builder, ``build_attention_indices``.

Covers the layer's ``run_build_attention_indices`` mode translation and the binding's
``build_attention_indices``: the window-then-compressed row layout, ``topk_length``, the
indexer-loss mode's physical rows, the padding mask, rows outside every sequence, and the
rejected inputs. The expected rows mirror the documented row layout for a small geometry.
"""

import pytest
import torch

import flash_train.flash_train_torch.dsa as dsa_binding
import flash_train.pytorch.dsa as dsa_layer

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="no visible HCU device")

ROWS, HALO, WINDOW, RATIO, WIDTH, TOTAL, CAPACITY, BASE = 6, 2, 3, 2, 2, 8, 6, 13
CU = [0, 6, 10]
CU_COMP = [0, 3, 5]
SELECTION = [[0, -1], [2, -1], [1, -1], [1, -1], [1, -1], [1, 0]]


def _expected(global_start, selection, for_loss=False):
    """The documented row layout of a small sequence-major geometry."""
    indices = [[-1] * TOTAL for _ in range(ROWS)]
    lengths = [0] * ROWS
    physical = [[-1] * WIDTH for _ in range(ROWS)]
    for row in range(ROWS):
        row_global = global_start + row
        seq = next((s for s in range(len(CU) - 1) if CU[s] <= row_global < CU[s + 1]), None)
        if seq is None:
            if for_loss:
                continue
            if TOTAL > 0:
                indices[row][0] = 0
                lengths[row] = 1
            continue
        position = row_global - CU[seq]
        window_count = min(WINDOW, position + 1)
        window_start = HALO + row - window_count + 1
        compressed_start = CU_COMP[seq]
        compressed_count = CU_COMP[seq + 1] - compressed_start
        visible = (position + 1) // RATIO if WIDTH > 0 and RATIO > 1 else 0

        def key(selected):
            if selected < 0 or compressed_count == 0 or selected >= compressed_count:
                return -1
            sequence_id = compressed_start + selected
            if sequence_id >= CAPACITY:
                return -1
            return sequence_id if 0 <= sequence_id < CAPACITY else -1

        if for_loss:
            for col in range(WIDTH):
                sequence_id = key(selection[row][col])
                physical[row][col] = sequence_id
                if sequence_id >= 0:
                    indices[row][col] = BASE + sequence_id
            for col in range(WIDTH, min(WIDTH + window_count, TOTAL)):
                indices[row][col] = window_start + col - WIDTH
            continue
        write = 0
        for col in range(min(window_count, TOTAL)):
            indices[row][col] = window_start + col
            write += 1
        if selection is None:
            held = min(visible, compressed_count, WIDTH)
            length = window_count + held
            for col in range(write, min(length, TOTAL)):
                sequence_id = key(col - window_count)
                if sequence_id >= 0:
                    indices[row][col] = BASE + sequence_id
            lengths[row] = length
            continue
        for col in range(WIDTH):
            sequence_id = key(selection[row][col])
            if sequence_id >= 0:
                indices[row][write] = BASE + sequence_id
                write += 1
        lengths[row] = write
    return indices, lengths, physical


def _cuda_tensor(values, dtype=torch.int32):
    return torch.tensor(values, device="cuda", dtype=dtype)


def _binding_call(
    topk_idxs,
    topk_length,
    physical_rows=None,
    *,
    compressed_topk=None,
    prefix_dtype=torch.int32,
    unpadded=None,
    padding=None,
    global_start=4,
):
    cu = _cuda_tensor(CU, prefix_dtype)
    cu_comp = _cuda_tensor(CU_COMP, prefix_dtype)
    dsa_binding.build_attention_indices(
        cu,
        unpadded,
        cu_comp,
        _cuda_tensor(SELECTION) if compressed_topk is None else compressed_topk,
        None,
        topk_idxs,
        topk_length,
        physical_rows,
        padding,
        global_start,
        HALO,
        WINDOW,
        RATIO,
        WIDTH,
        CAPACITY,
        BASE,
        True,
    )


@pytest.mark.parametrize("index_mode,selection", [(0, SELECTION), (1, None)])
def test_layer_builds_window_then_compressed_rows(index_mode, selection):
    indices = torch.full((ROWS, TOTAL), -99, device="cuda", dtype=torch.int32)
    lengths = torch.full((ROWS,), -99, device="cuda", dtype=torch.int32)
    cu = _cuda_tensor(CU)
    cu_comp = _cuda_tensor(CU_COMP)
    dsa_layer.run_build_attention_indices(
        cu,
        None,
        cu_comp,
        None if selection is None else _cuda_tensor(SELECTION),
        None,
        indices,
        lengths,
        None,
        None,
        4,
        HALO,
        WINDOW,
        RATIO,
        WIDTH,
        CAPACITY,
        BASE,
        index_mode,
        True,
        False,
    )
    expected_indices, expected_lengths, _ = _expected(4, selection)
    assert indices.cpu().tolist() == expected_indices
    assert lengths.cpu().tolist() == expected_lengths


def test_layer_indexer_loss_mode_writes_physical_rows():
    indices = torch.full((ROWS, TOTAL), -99, device="cuda", dtype=torch.int32)
    physical = torch.full((ROWS, WIDTH), -99, device="cuda", dtype=torch.int32)
    cu = _cuda_tensor(CU)
    cu_comp = _cuda_tensor(CU_COMP)
    dsa_layer.run_build_attention_indices(
        cu,
        None,
        cu_comp,
        _cuda_tensor(SELECTION),
        None,
        indices,
        None,
        physical,
        None,
        4,
        HALO,
        WINDOW,
        RATIO,
        WIDTH,
        CAPACITY,
        BASE,
        2,
        True,
        False,
    )
    expected_indices, _, expected_physical = _expected(4, SELECTION, for_loss=True)
    assert indices.cpu().tolist() == expected_indices
    assert physical.cpu().tolist() == expected_physical


def test_layer_writes_the_padding_mask():
    indices = torch.full((ROWS, TOTAL), -99, device="cuda", dtype=torch.int32)
    lengths = torch.full((ROWS,), -99, device="cuda", dtype=torch.int32)
    padding = torch.full((ROWS,), 255, device="cuda", dtype=torch.uint8)
    cu = _cuda_tensor(CU)
    cu_comp = _cuda_tensor(CU_COMP)
    unpadded = _cuda_tensor([0, 4, 8])
    dsa_layer.run_build_attention_indices(
        cu,
        unpadded,
        cu_comp,
        _cuda_tensor(SELECTION),
        None,
        indices,
        lengths,
        None,
        padding,
        0,
        HALO,
        WINDOW,
        RATIO,
        WIDTH,
        CAPACITY,
        BASE,
        0,
        True,
        True,
    )
    assert padding.cpu().tolist() == [0, 0, 0, 0, 1, 1]
    expected_indices, expected_lengths, _ = _expected(0, SELECTION)
    assert indices.cpu().tolist() == expected_indices
    assert lengths.cpu().tolist() == expected_lengths


def test_binding_accepts_int64_prefixes():
    topk_idxs = torch.full((ROWS, TOTAL), -99, device="cuda", dtype=torch.int32)
    lengths = torch.full((ROWS,), -99, device="cuda", dtype=torch.int32)
    _binding_call(topk_idxs, lengths, prefix_dtype=torch.int64)
    expected_indices, expected_lengths, _ = _expected(4, SELECTION)
    assert topk_idxs.cpu().tolist() == expected_indices
    assert lengths.cpu().tolist() == expected_lengths


def test_binding_rows_outside_every_sequence_get_the_single_zero():
    cu = _cuda_tensor([0, 6, 10])
    cu_comp = _cuda_tensor(CU_COMP)
    topk_idxs = torch.full((ROWS, TOTAL), -99, device="cuda", dtype=torch.int32)
    lengths = torch.full((ROWS,), -99, device="cuda", dtype=torch.int32)
    dsa_binding.build_attention_indices(
        cu,
        None,
        cu_comp,
        _cuda_tensor(SELECTION),
        None,
        topk_idxs,
        lengths,
        None,
        None,
        100,
        HALO,
        WINDOW,
        RATIO,
        WIDTH,
        CAPACITY,
        BASE,
        True,
    )
    assert topk_idxs.cpu().tolist() == [[0] + [-1] * (TOTAL - 1)] * ROWS
    assert lengths.cpu().tolist() == [1] * ROWS


def test_layer_runs_on_a_non_default_stream():
    indices = torch.full((ROWS, TOTAL), -99, device="cuda", dtype=torch.int32)
    lengths = torch.full((ROWS,), -99, device="cuda", dtype=torch.int32)
    cu = _cuda_tensor(CU)
    cu_comp = _cuda_tensor(CU_COMP)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        dsa_layer.run_build_attention_indices(
            cu,
            None,
            cu_comp,
            _cuda_tensor(SELECTION),
            None,
            indices,
            lengths,
            None,
            None,
            4,
            HALO,
            WINDOW,
            RATIO,
            WIDTH,
            CAPACITY,
            BASE,
            0,
            True,
            False,
        )
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    expected_indices, expected_lengths, _ = _expected(4, SELECTION)
    assert indices.cpu().tolist() == expected_indices
    assert lengths.cpu().tolist() == expected_lengths


def test_layer_refuses_an_unknown_index_mode():
    cu = _cuda_tensor(CU)
    with pytest.raises(ValueError, match="index_mode must be 0, 1 or 2"):
        dsa_layer.run_build_attention_indices(
            cu,
            None,
            None,
            None,
            None,
            torch.zeros(ROWS, TOTAL, device="cuda", dtype=torch.int32),
            None,
            None,
            None,
            4,
            HALO,
            WINDOW,
            RATIO,
            WIDTH,
            CAPACITY,
            BASE,
            3,
            True,
            False,
        )


def test_binding_rejects_a_cpu_tensor():
    cu = _cuda_tensor(CU).cpu()
    with pytest.raises(ValueError, match="build_attention_indices: cu_seqlens must be a tensor on a cuda device"):
        dsa_binding.build_attention_indices(
            cu,
            None,
            _cuda_tensor(CU_COMP),
            _cuda_tensor(SELECTION),
            None,
            torch.zeros(ROWS, TOTAL, device="cuda", dtype=torch.int32),
            torch.zeros(ROWS, device="cuda", dtype=torch.int32),
            None,
            None,
            4,
            HALO,
            WINDOW,
            RATIO,
            WIDTH,
            CAPACITY,
            BASE,
            True,
        )


def test_binding_rejects_a_non_contiguous_output():
    cu = _cuda_tensor(CU)
    cu_comp = _cuda_tensor(CU_COMP)
    scattered = torch.empty(ROWS, 16, device="cuda", dtype=torch.int32)
    topk_idxs = scattered[:, :TOTAL]
    topk_idxs.fill_(-99)
    assert not topk_idxs.is_contiguous()
    with pytest.raises(ValueError, match="non-contiguous"):
        dsa_binding.build_attention_indices(
            cu,
            None,
            cu_comp,
            _cuda_tensor(SELECTION),
            None,
            topk_idxs,
            torch.zeros(ROWS, device="cuda", dtype=torch.int32),
            None,
            None,
            4,
            HALO,
            WINDOW,
            RATIO,
            WIDTH,
            CAPACITY,
            BASE,
            True,
        )


def test_binding_rejects_a_rank_one_output():
    cu = _cuda_tensor(CU)
    cu_comp = _cuda_tensor(CU_COMP)
    with pytest.raises(RuntimeError, match="THD attention indices must be rank two"):
        dsa_binding.build_attention_indices(
            cu,
            None,
            cu_comp,
            _cuda_tensor(SELECTION),
            None,
            torch.zeros(ROWS, device="cuda", dtype=torch.int32),
            torch.zeros(ROWS, device="cuda", dtype=torch.int32),
            None,
            None,
            4,
            HALO,
            WINDOW,
            RATIO,
            WIDTH,
            CAPACITY,
            BASE,
            True,
        )


def test_binding_rejects_a_float_prefix():
    cu = _cuda_tensor(CU).to(torch.float32)
    cu_comp = _cuda_tensor(CU_COMP)
    with pytest.raises(RuntimeError, match="THD attention prefixes must use int32 or int64"):
        dsa_binding.build_attention_indices(
            cu,
            None,
            cu_comp,
            _cuda_tensor(SELECTION),
            None,
            torch.zeros(ROWS, TOTAL, device="cuda", dtype=torch.int32),
            torch.zeros(ROWS, device="cuda", dtype=torch.int32),
            None,
            None,
            4,
            HALO,
            WINDOW,
            RATIO,
            WIDTH,
            CAPACITY,
            BASE,
            True,
        )


def test_binding_rejects_a_compressed_prefix_off_the_prefix_dtype():
    cu = _cuda_tensor(CU)
    cu_comp = _cuda_tensor(CU_COMP).to(torch.int64)
    with pytest.raises(RuntimeError, match="cu_compressed must be rank 1"):
        dsa_binding.build_attention_indices(
            cu,
            None,
            cu_comp,
            _cuda_tensor(SELECTION),
            None,
            torch.zeros(ROWS, TOTAL, device="cuda", dtype=torch.int32),
            torch.zeros(ROWS, device="cuda", dtype=torch.int32),
            None,
            None,
            4,
            HALO,
            WINDOW,
            RATIO,
            WIDTH,
            CAPACITY,
            BASE,
            True,
        )


def test_binding_rejects_a_total_width_below_window_plus_compressed():
    cu = _cuda_tensor(CU)
    cu_comp = _cuda_tensor(CU_COMP)
    with pytest.raises(RuntimeError, match="invalid THD attention geometry"):
        dsa_binding.build_attention_indices(
            cu,
            None,
            cu_comp,
            _cuda_tensor(SELECTION),
            None,
            torch.zeros(ROWS, 4, device="cuda", dtype=torch.int32),
            torch.zeros(ROWS, device="cuda", dtype=torch.int32),
            None,
            None,
            4,
            HALO,
            WINDOW,
            RATIO,
            WIDTH,
            CAPACITY,
            BASE,
            True,
        )


def test_binding_rejects_a_missing_topk_length_in_ordinary_mode():
    cu = _cuda_tensor(CU)
    cu_comp = _cuda_tensor(CU_COMP)
    with pytest.raises(RuntimeError, match="topk_length is missing"):
        dsa_binding.build_attention_indices(
            cu,
            None,
            cu_comp,
            _cuda_tensor(SELECTION),
            None,
            torch.zeros(ROWS, TOTAL, device="cuda", dtype=torch.int32),
            None,
            None,
            None,
            4,
            HALO,
            WINDOW,
            RATIO,
            WIDTH,
            CAPACITY,
            BASE,
            True,
        )


def test_binding_rejects_a_padding_mask_without_an_unpadded_prefix():
    cu = _cuda_tensor(CU)
    cu_comp = _cuda_tensor(CU_COMP)
    with pytest.raises(RuntimeError, match="THD padding mask requires an unpadded prefix"):
        dsa_binding.build_attention_indices(
            cu,
            None,
            cu_comp,
            _cuda_tensor(SELECTION),
            None,
            torch.zeros(ROWS, TOTAL, device="cuda", dtype=torch.int32),
            torch.zeros(ROWS, device="cuda", dtype=torch.int32),
            None,
            torch.zeros(ROWS, device="cuda", dtype=torch.uint8),
            4,
            HALO,
            WINDOW,
            RATIO,
            WIDTH,
            CAPACITY,
            BASE,
            True,
        )


def test_binding_rejects_an_unpadded_prefix_off_the_length():
    cu = _cuda_tensor(CU)
    cu_comp = _cuda_tensor(CU_COMP)
    unpadded = _cuda_tensor([0, 4])
    with pytest.raises(RuntimeError, match="cu_unpadded must be rank 1"):
        dsa_binding.build_attention_indices(
            cu,
            unpadded,
            cu_comp,
            _cuda_tensor(SELECTION),
            None,
            torch.zeros(ROWS, TOTAL, device="cuda", dtype=torch.int32),
            torch.zeros(ROWS, device="cuda", dtype=torch.int32),
            None,
            torch.zeros(ROWS, device="cuda", dtype=torch.uint8),
            4,
            HALO,
            WINDOW,
            RATIO,
            WIDTH,
            CAPACITY,
            BASE,
            True,
        )


def test_binding_rejects_indexer_loss_without_a_selection():
    cu = _cuda_tensor(CU)
    cu_comp = _cuda_tensor(CU_COMP)
    physical = torch.zeros(ROWS, WIDTH, device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="missing THD attention inputs for the selected mode"):
        dsa_binding.build_attention_indices(
            cu,
            None,
            cu_comp,
            None,
            None,
            torch.zeros(ROWS, TOTAL, device="cuda", dtype=torch.int32),
            None,
            physical,
            None,
            4,
            HALO,
            WINDOW,
            RATIO,
            WIDTH,
            CAPACITY,
            BASE,
            True,
        )


def test_binding_rejects_indexer_loss_with_topk_lengths():
    cu = _cuda_tensor(CU)
    cu_comp = _cuda_tensor(CU_COMP)
    physical = torch.zeros(ROWS, WIDTH, device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="THD indexer loss requires physical rows instead of topk lengths"):
        dsa_binding.build_attention_indices(
            cu,
            None,
            cu_comp,
            _cuda_tensor(SELECTION),
            None,
            torch.zeros(ROWS, TOTAL, device="cuda", dtype=torch.int32),
            torch.zeros(ROWS, device="cuda", dtype=torch.int32),
            physical,
            None,
            4,
            HALO,
            WINDOW,
            RATIO,
            WIDTH,
            CAPACITY,
            BASE,
            True,
        )


def test_binding_takes_positional_arguments_only():
    cu = _cuda_tensor(CU)
    with pytest.raises(TypeError):
        dsa_binding.build_attention_indices(
            cu_seqlens=cu,
            topk_idxs=torch.zeros(ROWS, TOTAL, device="cuda", dtype=torch.int32),
            topk_length=torch.zeros(ROWS, device="cuda", dtype=torch.int32),
            global_start=4,
            d_window=HALO,
            window_size=WINDOW,
            ratio=RATIO,
            compressed_width=WIDTH,
            compressed_rows=CAPACITY,
            compressed_base=BASE,
            compressed_is_sequence_major=True,
        )
