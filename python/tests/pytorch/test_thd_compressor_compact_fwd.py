# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""API behaviour of the THD compressor input compaction forward.

Covers the layer's ``run_compressor_input_compact_fwd`` and the binding's
``compressor_input_compact_forward``: the six caller-owned output buffers (the gathered
groups, the group ids and positions, and the three prefixes), the halo, non-contiguous
sources through the layer, and the rejected inputs. The expected buffers follow the
documented slot conventions for a small packed batch.
"""

import pytest
import torch

import flash_train.flash_train_torch.dsa as dsa_binding
import flash_train.pytorch.dsa as dsa_layer

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="no visible HCU device")


def _rand(*shape, dtype=torch.float32, seed=0):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(*shape, device="cuda", generator=generator).to(dtype)


def test_layer_identity_gather_with_no_halo():
    """One sequence covering the rank exactly: the compact rows are the hidden rows."""
    l_local, ratio, capacity, row_width = 4, 2, 2, 5
    hidden = _rand(l_local, row_width, seed=31)
    compact = torch.full((capacity * ratio, row_width), -99.0, device="cuda")
    group_ids = torch.full((capacity,), -99, device="cuda", dtype=torch.int32)
    positions = torch.full_like(group_ids, -99)
    cu = torch.tensor([0, 4], device="cuda", dtype=torch.int32)
    local_cu = torch.full_like(cu, -99)
    local_cu_comp = torch.full_like(cu, -99)
    global_cu_comp = torch.full_like(cu, -99)
    dsa_layer.run_compressor_input_compact_fwd(
        hidden,
        torch.zeros((0, row_width), device="cuda"),
        compact,
        cu,
        group_ids,
        positions,
        local_cu,
        local_cu_comp,
        global_cu_comp,
        0,
        ratio,
        0,
    )
    assert torch.equal(compact, hidden)
    assert group_ids.cpu().tolist() == [0, 1]
    assert positions.cpu().tolist() == [0, 2]
    assert local_cu.cpu().tolist() == [0, 4]
    assert local_cu_comp.cpu().tolist() == [0, 2]
    assert global_cu_comp.cpu().tolist() == [0, 2]


def test_layer_reads_the_halo_rows_of_the_first_group():
    """Five sequences, three visible groups."""
    cu_values = [0, 0, 3, 11, 11, 17]
    l_local, row_width, capacity, ratio, d_comp, halo_rows = 6, 5, 5, 2, 1, 3
    hidden = torch.arange(l_local * row_width, dtype=torch.float32).reshape(l_local, row_width).cuda()
    halo = torch.arange(-halo_rows * row_width, 0, dtype=torch.float32).reshape(halo_rows, row_width).cuda()
    compact = torch.full((capacity * ratio, row_width), -99.0, device="cuda")
    group_ids = torch.full((capacity,), -99, device="cuda", dtype=torch.int32)
    positions = torch.full_like(group_ids, -99)
    cu = torch.tensor(cu_values, device="cuda", dtype=torch.int32)
    local_cu = torch.full_like(cu, -99)
    local_cu_comp = torch.full_like(cu, -99)
    global_cu_comp = torch.full_like(cu, -99)
    dsa_layer.run_compressor_input_compact_fwd(
        hidden,
        halo,
        compact,
        cu,
        group_ids,
        positions,
        local_cu,
        local_cu_comp,
        global_cu_comp,
        6,
        ratio,
        d_comp,
    )
    expected_compact = torch.zeros((capacity * ratio, row_width))
    expected_compact[0] = halo[-1].cpu()
    expected_compact[1:6] = hidden[:5].cpu()
    assert torch.equal(compact.cpu(), expected_compact)
    assert group_ids.cpu().tolist() == [1, 2, 3, -1, -1]
    assert positions.cpu().tolist() == [2, 4, 6, 0, 0]
    assert local_cu.cpu().tolist() == [0, 0, 0, 6, 6, 6]
    assert local_cu_comp.cpu().tolist() == [0, 0, 0, 3, 3, 3]
    assert global_cu_comp.cpu().tolist() == [0, 0, 1, 5, 5, 8]


def test_layer_accepts_a_strided_hidden_source():
    """A strided view of the local rows is contiguous on the way to the SDK."""
    l_local, ratio, capacity, row_width = 4, 2, 2, 5
    storage = _rand(l_local, 3, row_width, seed=33)
    hidden = storage[:, 1, :]
    assert not hidden.is_contiguous()
    compact = torch.zeros((capacity * ratio, row_width), device="cuda")
    group_ids = torch.full((capacity,), -99, device="cuda", dtype=torch.int32)
    positions = torch.full_like(group_ids, -99)
    cu = torch.tensor([0, 4], device="cuda", dtype=torch.int32)
    local_cu = torch.zeros_like(cu)
    local_cu_comp = torch.zeros_like(cu)
    global_cu_comp = torch.zeros_like(cu)
    dsa_layer.run_compressor_input_compact_fwd(
        hidden,
        torch.zeros((0, row_width), device="cuda"),
        compact,
        cu,
        group_ids,
        positions,
        local_cu,
        local_cu_comp,
        global_cu_comp,
        0,
        ratio,
        0,
    )
    assert torch.equal(compact, hidden.contiguous())


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_layer_accepts_every_supported_dtype(dtype):
    l_local, ratio, capacity, row_width = 4, 2, 2, 5
    hidden = _rand(l_local, row_width, dtype=dtype, seed=35)
    compact = torch.zeros((capacity * ratio, row_width), device="cuda", dtype=dtype)
    group_ids = torch.full((capacity,), -99, device="cuda", dtype=torch.int32)
    positions = torch.full_like(group_ids, -99)
    cu = torch.tensor([0, 4], device="cuda", dtype=torch.int32)
    local_cu = torch.zeros_like(cu)
    local_cu_comp = torch.zeros_like(cu)
    global_cu_comp = torch.zeros_like(cu)
    dsa_layer.run_compressor_input_compact_fwd(
        hidden,
        torch.zeros((0, row_width), device="cuda", dtype=dtype),
        compact,
        cu,
        group_ids,
        positions,
        local_cu,
        local_cu_comp,
        global_cu_comp,
        0,
        ratio,
        0,
    )
    assert torch.equal(compact, hidden)


def test_layer_runs_on_a_non_default_stream():
    l_local, ratio, capacity, row_width = 4, 2, 2, 5
    hidden = _rand(l_local, row_width, seed=37)
    compact = torch.zeros((capacity * ratio, row_width), device="cuda")
    group_ids = torch.full((capacity,), -99, device="cuda", dtype=torch.int32)
    positions = torch.full_like(group_ids, -99)
    cu = torch.tensor([0, 4], device="cuda", dtype=torch.int32)
    local_cu = torch.zeros_like(cu)
    local_cu_comp = torch.zeros_like(cu)
    global_cu_comp = torch.zeros_like(cu)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        dsa_layer.run_compressor_input_compact_fwd(
            hidden,
            torch.zeros((0, row_width), device="cuda"),
            compact,
            cu,
            group_ids,
            positions,
            local_cu,
            local_cu_comp,
            global_cu_comp,
            0,
            ratio,
            0,
        )
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    assert torch.equal(compact, hidden)


def test_binding_takes_positional_arguments_only():
    cu = torch.tensor([0, 4], device="cuda", dtype=torch.int32)
    with pytest.raises(TypeError):
        dsa_binding.compressor_input_compact_forward(
            hidden_local=torch.zeros(4, 5, device="cuda"),
            boundary_hidden=torch.zeros(0, 5, device="cuda"),
            cu_seqlens=cu,
            hidden_compact=torch.zeros(4, 5, device="cuda"),
            comp_ids=torch.zeros(2, device="cuda", dtype=torch.int32),
            position_ids=torch.zeros(2, device="cuda", dtype=torch.int32),
            local_cu_seqlens=torch.zeros_like(cu),
            local_cu_seqlens_comp=torch.zeros_like(cu),
            cu_seqlens_comp=torch.zeros_like(cu),
            global_start=0,
            ratio=2,
            d_comp=0,
        )


def test_binding_rejects_a_cpu_tensor():
    cu = torch.tensor([0, 4], device="cuda", dtype=torch.int32)
    with pytest.raises(
        ValueError, match="compressor_input_compact_forward: hidden_local must be a tensor on a cuda device"
    ):
        dsa_binding.compressor_input_compact_forward(
            torch.zeros(4, 5),
            torch.zeros(0, 5),
            cu,
            torch.zeros(4, 5, device="cuda"),
            torch.zeros(2, device="cuda", dtype=torch.int32),
            torch.zeros(2, device="cuda", dtype=torch.int32),
            torch.zeros_like(cu),
            torch.zeros_like(cu),
            torch.zeros_like(cu),
            0,
            2,
            0,
        )


def test_binding_rejects_a_non_contiguous_hidden():
    cu = torch.tensor([0, 4], device="cuda", dtype=torch.int32)
    hidden = torch.zeros(4, 3, 5, device="cuda")[:, 1, :]
    assert not hidden.is_contiguous()
    with pytest.raises(ValueError, match="non-contiguous"):
        dsa_binding.compressor_input_compact_forward(
            hidden,
            torch.zeros(0, 5, device="cuda"),
            cu,
            torch.zeros(4, 5, device="cuda"),
            torch.zeros(2, device="cuda", dtype=torch.int32),
            torch.zeros(2, device="cuda", dtype=torch.int32),
            torch.zeros_like(cu),
            torch.zeros_like(cu),
            torch.zeros_like(cu),
            0,
            2,
            0,
        )


@pytest.mark.parametrize("dtype", [torch.int32, torch.float64])
def test_binding_rejects_unsupported_hidden_dtypes(dtype):
    cu = torch.tensor([0, 4], device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="hidden must be a tensor of rank one or more in FP32, FP16 or BF16"):
        dsa_binding.compressor_input_compact_forward(
            torch.zeros(4, 5, device="cuda", dtype=dtype),
            torch.zeros(0, 5, device="cuda", dtype=dtype),
            cu,
            torch.zeros(4, 5, device="cuda", dtype=dtype),
            torch.zeros(2, device="cuda", dtype=torch.int32),
            torch.zeros(2, device="cuda", dtype=torch.int32),
            torch.zeros_like(cu),
            torch.zeros_like(cu),
            torch.zeros_like(cu),
            0,
            2,
            0,
        )


def test_binding_rejects_a_halo_off_the_hidden_trailing_shape():
    cu = torch.tensor([0, 4], device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="halo must have hidden's rank, dimensions but the first, and dtype"):
        dsa_binding.compressor_input_compact_forward(
            torch.zeros(4, 5, device="cuda"),
            torch.zeros(1, 6, device="cuda"),
            cu,
            torch.zeros(4, 5, device="cuda"),
            torch.zeros(2, device="cuda", dtype=torch.int32),
            torch.zeros(2, device="cuda", dtype=torch.int32),
            torch.zeros_like(cu),
            torch.zeros_like(cu),
            torch.zeros_like(cu),
            0,
            2,
            0,
        )


def test_binding_rejects_a_compact_off_the_hidden_dtype():
    cu = torch.tensor([0, 4], device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="compact must have hidden's rank, dimensions but the first, and dtype"):
        dsa_binding.compressor_input_compact_forward(
            torch.zeros(4, 5, device="cuda"),
            torch.zeros(0, 5, device="cuda"),
            cu,
            torch.zeros(4, 5, device="cuda", dtype=torch.float16),
            torch.zeros(2, device="cuda", dtype=torch.int32),
            torch.zeros(2, device="cuda", dtype=torch.int32),
            torch.zeros_like(cu),
            torch.zeros_like(cu),
            torch.zeros_like(cu),
            0,
            2,
            0,
        )


def test_binding_rejects_a_compact_row_count_off_the_ratio():
    cu = torch.tensor([0, 4], device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="invalid THD compressor geometry"):
        dsa_binding.compressor_input_compact_forward(
            torch.zeros(4, 5, device="cuda"),
            torch.zeros(0, 5, device="cuda"),
            cu,
            torch.zeros(5, 5, device="cuda"),
            torch.zeros(2, device="cuda", dtype=torch.int32),
            torch.zeros(2, device="cuda", dtype=torch.int32),
            torch.zeros_like(cu),
            torch.zeros_like(cu),
            torch.zeros_like(cu),
            0,
            2,
            0,
        )


def test_binding_rejects_group_ids_off_the_capacity():
    cu = torch.tensor([0, 4], device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="group_ids must be rank 1 with dimensions"):
        dsa_binding.compressor_input_compact_forward(
            torch.zeros(4, 5, device="cuda"),
            torch.zeros(0, 5, device="cuda"),
            cu,
            torch.zeros(4, 5, device="cuda"),
            torch.zeros(3, device="cuda", dtype=torch.int32),
            torch.zeros(2, device="cuda", dtype=torch.int32),
            torch.zeros_like(cu),
            torch.zeros_like(cu),
            torch.zeros_like(cu),
            0,
            2,
            0,
        )


def test_binding_rejects_an_int64_local_prefix():
    cu = torch.tensor([0, 4], device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="local_cu must be rank 1"):
        dsa_binding.compressor_input_compact_forward(
            torch.zeros(4, 5, device="cuda"),
            torch.zeros(0, 5, device="cuda"),
            cu,
            torch.zeros(4, 5, device="cuda"),
            torch.zeros(2, device="cuda", dtype=torch.int32),
            torch.zeros(2, device="cuda", dtype=torch.int32),
            torch.zeros_like(cu).to(torch.int64),
            torch.zeros_like(cu),
            torch.zeros_like(cu),
            0,
            2,
            0,
        )


def test_binding_rejects_an_int64_cu_seqlens():
    cu = torch.tensor([0, 4], device="cuda", dtype=torch.int64)
    with pytest.raises(RuntimeError, match="cu_seqlens must be rank 1 in INT32"):
        dsa_binding.compressor_input_compact_forward(
            torch.zeros(4, 5, device="cuda"),
            torch.zeros(0, 5, device="cuda"),
            cu,
            torch.zeros(4, 5, device="cuda"),
            torch.zeros(2, device="cuda", dtype=torch.int32),
            torch.zeros(2, device="cuda", dtype=torch.int32),
            torch.zeros_like(cu),
            torch.zeros_like(cu),
            torch.zeros_like(cu),
            0,
            2,
            0,
        )


@pytest.mark.parametrize("ratio,d_comp", [(0, 0), (2, 2)])
def test_binding_rejects_an_invalid_compressor_geometry(ratio, d_comp):
    cu = torch.tensor([0, 4], device="cuda", dtype=torch.int32)
    halo_rows = 1
    with pytest.raises(RuntimeError, match="invalid THD compressor geometry"):
        dsa_binding.compressor_input_compact_forward(
            torch.zeros(4, 5, device="cuda"),
            torch.zeros(halo_rows, 5, device="cuda"),
            cu,
            torch.zeros(4, 5, device="cuda"),
            torch.zeros(2, device="cuda", dtype=torch.int32),
            torch.zeros(2, device="cuda", dtype=torch.int32),
            torch.zeros_like(cu),
            torch.zeros_like(cu),
            torch.zeros_like(cu),
            0,
            ratio,
            d_comp,
        )
