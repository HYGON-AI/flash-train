# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""API tests of compactify: the compactify_wrapper layer and the flash_train_torch.dsa.compactify binding."""

import pytest
import torch

import flash_train.pytorch.dsa as layer
from flash_train.flash_train_torch import dsa as binding

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="no visible HCU device")

SEED = 7


def selection_indices(shape, seed=SEED):
    generator = torch.Generator(device="cuda")
    generator.manual_seed(seed)
    return torch.randint(-1, 32, shape, device="cuda", generator=generator, dtype=torch.int32)


def test_binding_returns_output_and_topk_length_of_the_documented_shapes_and_dtypes():
    indices = selection_indices((3, 8))
    output, topk_length = binding.compactify(indices=indices)
    assert output.shape == (3, 8) and output.dtype == torch.int32
    assert topk_length.shape == (3,) and topk_length.dtype == torch.int32
    assert output.device.type == "cuda" and topk_length.device.type == "cuda"


def test_layer_returns_indices_and_topk_length_of_the_documented_shapes_and_dtypes():
    indices = selection_indices((3, 8))
    result = layer.compactify_wrapper(indices)
    assert isinstance(result, dict) and set(result) == {"indices", "topk_length"}
    assert result["indices"].shape == (3, 8) and result["indices"].dtype == torch.int32
    assert result["topk_length"].shape == (3,) and result["topk_length"].dtype == torch.int32


@pytest.mark.parametrize("shape", [(1, 3), (7, 17), (33, 64)])
def test_valid_entries_are_packed_to_the_front_in_order(shape):
    indices = selection_indices(shape)
    indices[0, :] = -1
    output, topk_length = binding.compactify(indices=indices)
    counts = (indices >= 0).sum(dim=-1).to(torch.int32)
    assert torch.equal(topk_length, counts)
    for row in range(shape[0]):
        expected = indices[row][indices[row] >= 0]
        assert torch.equal(output[row, : expected.numel()], expected)


def test_zero_is_valid_and_any_negative_entry_is_invalid():
    indices = torch.tensor([[0, -1, -5, 3], [-2, 7, 0, -1]], device="cuda", dtype=torch.int32)
    output, topk_length = binding.compactify(indices=indices)
    assert torch.equal(topk_length, torch.tensor([2, 2], device="cuda", dtype=torch.int32))
    assert torch.equal(output[0, :2], torch.tensor([0, 3], device="cuda", dtype=torch.int32))
    assert torch.equal(output[1, :2], torch.tensor([7, 0], device="cuda", dtype=torch.int32))


def test_a_row_of_all_invalid_entries_has_length_zero():
    # A zero length writes no entry: the row's content is not part of the contract.
    indices = torch.full((2, 5), -1, device="cuda", dtype=torch.int32)
    output, topk_length = binding.compactify(indices=indices)
    assert torch.equal(topk_length, torch.zeros(2, device="cuda", dtype=torch.int32))
    assert output.shape == (2, 5)


def test_a_fully_valid_row_is_copied_in_order():
    generator = torch.Generator(device="cuda")
    generator.manual_seed(SEED)
    indices = torch.randint(0, 32, (4, 9), device="cuda", generator=generator, dtype=torch.int32)
    output, topk_length = binding.compactify(indices=indices)
    assert torch.equal(topk_length, torch.full((4,), 9, device="cuda", dtype=torch.int32))
    assert torch.equal(output, indices)


def test_rejects_indices_that_are_not_int32():
    indices = selection_indices((3, 8)).to(torch.int64)
    with pytest.raises(RuntimeError, match="indices must be INT32"):
        binding.compactify(indices=indices)


@pytest.mark.parametrize("rank", [1, 3])
def test_rejects_indices_of_the_wrong_rank(rank):
    indices = selection_indices((3, 8))
    broken = indices[0] if rank == 1 else indices[:, None, :]
    with pytest.raises(RuntimeError, match="indices must be"):
        binding.compactify(indices=broken)


def test_rejects_cpu_tensors():
    indices = selection_indices((3, 8)).cpu()
    with pytest.raises(ValueError, match="cuda device"):
        binding.compactify(indices=indices)
    with pytest.raises(ValueError, match="cuda device"):
        layer.compactify_wrapper(indices)


def test_binding_rejects_non_contiguous_tensors():
    indices = selection_indices((8, 3)).t()
    assert not indices.is_contiguous()
    with pytest.raises(ValueError, match="non-contiguous"):
        binding.compactify(indices=indices)


def test_layer_accepts_non_contiguous_indices():
    wide = selection_indices((3, 16))
    indices = wide[:, ::2]
    assert not indices.is_contiguous()
    result = layer.compactify_wrapper(indices)
    assert result["indices"].shape == (3, 8)
    assert result["topk_length"].shape == (3,)


def test_runs_on_a_non_default_stream():
    indices = selection_indices((3, 8))
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        result = layer.compactify_wrapper(indices)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    assert result["indices"].shape == (3, 8)
    assert result["indices"].dtype == torch.int32
