# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""API behaviour of the THD compressor rank-row map, ``compressor_rank_row``.

Covers the layer's ``run_compressor_rank_row`` and the binding's ``compressor_rank_row``:
the caller-owned ``seq_to_rank_row`` buffer (``c_cap * rank + slot`` entries, -1 when unmapped),
and the rejected inputs around the int32 prefixes and the geometry scalars.
"""

import pytest
import torch

import flash_train.flash_train_torch.dsa as dsa_binding
import flash_train.pytorch.dsa as dsa_layer

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="no visible HCU device")


def _cuda_tensor(values, dtype=torch.int32):
    return torch.tensor(values, device="cuda", dtype=dtype)


def test_layer_maps_single_rank_groups_in_order():
    """One rank holding every token: each group maps to its own slot, the tail is -1."""
    rows, ratio, halo, cp_size, capacity = 8, 2, 2, 1, 6
    cu = _cuda_tensor([0, 8])
    cu_comp = _cuda_tensor([0, 4])
    output = torch.full((11,), -99, device="cuda", dtype=torch.int32)
    dsa_layer.run_compressor_rank_row(cu, cu_comp, output, rows, cp_size, ratio, halo, capacity)
    # The kernel overwrites every entry of the buffer: the four groups' slots, then -1 past them.
    assert output.cpu().tolist() == [0, 1, 2, 3] + [-1] * 7


def test_layer_maps_multi_rank_groups():
    """Three ranks of six rows, five slots each."""
    cu = _cuda_tensor([0, 0, 3, 11, 11, 17])
    cu_comp = _cuda_tensor([0, 0, 1, 5, 5, 8])
    output = torch.full((11,), -99, device="cuda", dtype=torch.int32)
    dsa_layer.run_compressor_rank_row(cu, cu_comp, output, 6, 3, 2, 1, 5)
    assert output.cpu().tolist() == [0, 1, 5, 6, 7, 10, 11, 12, -1, -1, -1]


def test_binding_accepts_an_empty_prefix_map():
    """No sequence: every entry stays unmapped."""
    cu = _cuda_tensor([0])
    cu_comp = _cuda_tensor([0])
    output = torch.full((3,), -99, device="cuda", dtype=torch.int32)
    dsa_binding.compressor_rank_row(cu, cu_comp, output, 8, 1, 2, 0, 2)
    assert output.cpu().tolist() == [-1, -1, -1]


def test_layer_writes_only_its_own_entries():
    """Entries around the caller's buffer are left alone."""
    cu = _cuda_tensor([0, 8])
    cu_comp = _cuda_tensor([0, 4])
    storage = torch.full((13,), -99, device="cuda", dtype=torch.int32)
    output = storage[1:12]
    dsa_layer.run_compressor_rank_row(cu, cu_comp, output, 8, 1, 2, 2, 6)
    assert storage.cpu().tolist() == [-99] + [0, 1, 2, 3] + [-1] * 7 + [-99]


def test_layer_runs_on_a_non_default_stream():
    cu = _cuda_tensor([0, 8])
    cu_comp = _cuda_tensor([0, 4])
    output = torch.full((6,), -99, device="cuda", dtype=torch.int32)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        dsa_layer.run_compressor_rank_row(cu, cu_comp, output, 8, 1, 2, 2, 6)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    assert output.cpu().tolist() == [0, 1, 2, 3, -1, -1]


def test_binding_takes_positional_arguments_only():
    cu = _cuda_tensor([0, 8])
    cu_comp = _cuda_tensor([0, 4])
    with pytest.raises(TypeError):
        dsa_binding.compressor_rank_row(
            cu_seqlens=cu,
            cu_seqlens_comp=cu_comp,
            seq_to_rank_row=torch.zeros(6, device="cuda", dtype=torch.int32),
            l_local=8,
            cp_size=1,
            ratio=2,
            d_comp=2,
            c_cap=6,
        )


def test_binding_rejects_a_cpu_tensor():
    cu = _cuda_tensor([0, 8]).cpu()
    cu_comp = _cuda_tensor([0, 4])
    with pytest.raises(ValueError, match="compressor_rank_row: cu_seqlens must be a tensor on a cuda device"):
        dsa_binding.compressor_rank_row(cu, cu_comp, torch.zeros(6, device="cuda", dtype=torch.int32), 8, 1, 2, 2, 6)


def test_binding_rejects_a_non_contiguous_output():
    cu = _cuda_tensor([0, 8])
    cu_comp = _cuda_tensor([0, 4])
    storage = torch.zeros(13, device="cuda", dtype=torch.int32)
    output = storage[1:12:2]
    assert not output.is_contiguous()
    with pytest.raises(ValueError, match="non-contiguous"):
        dsa_binding.compressor_rank_row(cu, cu_comp, output, 8, 1, 2, 2, 6)


def test_binding_rejects_an_int64_cu_seqlens():
    cu = _cuda_tensor([0, 8], torch.int64)
    cu_comp = _cuda_tensor([0, 4])
    with pytest.raises(RuntimeError, match="cu_seqlens must be rank 1 in INT32"):
        dsa_binding.compressor_rank_row(cu, cu_comp, torch.zeros(6, device="cuda", dtype=torch.int32), 8, 1, 2, 2, 6)


def test_binding_rejects_a_cu_seqlens_comp_off_the_prefix_length():
    cu = _cuda_tensor([0, 8])
    cu_comp = _cuda_tensor([0, 4, 4])
    with pytest.raises(RuntimeError, match="cu_seqlens_comp must be rank 1"):
        dsa_binding.compressor_rank_row(cu, cu_comp, torch.zeros(6, device="cuda", dtype=torch.int32), 8, 1, 2, 2, 6)


def test_binding_rejects_a_rank_two_output():
    cu = _cuda_tensor([0, 8])
    cu_comp = _cuda_tensor([0, 4])
    with pytest.raises(RuntimeError, match="THD compressor rank map must be rank one"):
        dsa_binding.compressor_rank_row(cu, cu_comp, torch.zeros(3, 2, device="cuda", dtype=torch.int32), 8, 1, 2, 2, 6)


@pytest.mark.parametrize("local_rows,cp_size,ratio,capacity", [(0, 1, 2, 6), (8, 0, 2, 6), (8, 1, 0, 6), (8, 1, 2, 0)])
def test_binding_rejects_an_invalid_geometry(local_rows, cp_size, ratio, capacity):
    cu = _cuda_tensor([0, 8])
    cu_comp = _cuda_tensor([0, 4])
    with pytest.raises(RuntimeError, match="invalid THD compressor rank-row geometry"):
        dsa_binding.compressor_rank_row(
            cu, cu_comp, torch.zeros(6, device="cuda", dtype=torch.int32), local_rows, cp_size, ratio, 2, capacity
        )


def test_binding_rejects_overlapping_output_and_prefix():
    cu = _cuda_tensor([0, 8])
    cu_comp = _cuda_tensor([0, 4])
    storage = torch.zeros(20, device="cuda", dtype=torch.int32)
    cu_view = storage[:2]
    cu_view.copy_(cu)
    output = storage[1:7]
    assert output.data_ptr() < cu_view.data_ptr() + cu_view.numel() * cu_view.element_size()
    with pytest.raises(RuntimeError, match="rank_rows overlaps cu_seqlens"):
        dsa_binding.compressor_rank_row(cu_view, cu_comp, output, 8, 1, 2, 2, 6)
