# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""API tests of the indexer top-K: the indexer_top_k_wrapper layer and the flash_train_torch.dsa.indexer_topk binding."""

import pytest
import torch

import flash_train.pytorch.dsa as layer
from flash_train.flash_train_torch import dsa as binding

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="no visible HCU device")

SEED = 719


def values_and_lengths(rows=5, columns=17, lengths=(0, 1, 8, 16, 17), seed=SEED):
    generator = torch.Generator(device="cuda")
    generator.manual_seed(seed)
    values = torch.randperm(columns, device="cuda", generator=generator).float().repeat(rows, 1)
    for row in range(rows):
        values[row] = values[row] + row
    seq_lens = torch.tensor(lengths, device="cuda", dtype=torch.int32)
    return values, seq_lens


def test_binding_returns_indices_and_values_of_the_documented_shapes_and_dtypes():
    values, seq_lens = values_and_lengths()
    indices, selected = binding.indexer_topk(input_values=values, seq_lens=seq_lens, top_k=4)
    assert indices.shape == (5, 4) and indices.dtype == torch.int32
    assert selected.shape == (5, 4) and selected.dtype == torch.float32


def test_layer_returns_indices_and_values_of_the_documented_shapes_and_dtypes():
    values, seq_lens = values_and_lengths()
    result = layer.indexer_top_k_wrapper(values, seq_lens, 4)
    assert isinstance(result, dict) and set(result) == {"indices", "values"}
    assert result["indices"].shape == (5, 4) and result["indices"].dtype == torch.int32
    assert result["values"].shape == (5, 4) and result["values"].dtype == torch.float32


def test_layer_holds_the_values_back_when_return_val_is_false():
    values, seq_lens = values_and_lengths()
    result = layer.indexer_top_k_wrapper(values, seq_lens, 4, return_val=False)
    assert result["indices"].shape == (5, 4)
    assert result["values"] is None


def test_binding_returns_no_values_without_order_values():
    values, seq_lens = values_and_lengths()
    indices, selected = binding.indexer_topk(input_values=values, seq_lens=seq_lens, top_k=4, order_values=False)
    assert indices.shape == (5, 4)
    assert selected is None


def test_rows_only_see_their_visible_prefix():
    values, seq_lens = values_and_lengths(lengths=(0, 1, 8, 16, 17))
    indices, selected = binding.indexer_topk(input_values=values, seq_lens=seq_lens, top_k=4)
    valid = indices >= 0
    counts = torch.minimum(seq_lens, torch.tensor(4, device="cuda", dtype=torch.int32))
    assert torch.equal(valid.sum(dim=-1), counts)
    assert (indices[valid] < seq_lens[:, None].expand(5, 4)[valid]).all()
    assert torch.isinf(selected[~valid]).all() and (selected[~valid] < 0).all()
    assert torch.isfinite(selected[valid]).all()


def test_next_n_groups_the_rows_into_blocks():
    generator = torch.Generator(device="cuda")
    generator.manual_seed(SEED)
    values = torch.rand(4, 17, device="cuda", generator=generator)
    seq_lens = torch.tensor([17, 5], device="cuda", dtype=torch.int32)
    indices, selected = binding.indexer_topk(input_values=values, seq_lens=seq_lens, top_k=6, next_n=2)
    # Row i of a block sees seq_lens[row // next_n] - (next_n - 1 - i) keys.
    counts = torch.tensor([6, 6, 4, 5], device="cuda", dtype=torch.int32)
    assert torch.equal((indices >= 0).sum(dim=-1), counts)
    block_lengths = seq_lens.repeat_interleave(2)
    assert (indices[indices >= 0] < block_lengths[:, None].expand(4, 6)[indices >= 0]).all()
    assert torch.isinf(selected[selected < 0]).all()


def test_ordered_values_descend_and_point_at_their_indices():
    values, seq_lens = values_and_lengths()
    indices, selected = binding.indexer_topk(input_values=values, seq_lens=seq_lens, top_k=4)
    for row in range(5):
        count = int((indices[row] >= 0).sum())
        if count > 1:
            assert (selected[row, 1:count] <= selected[row, : count - 1]).all()
    gathered = values.gather(1, indices.clamp_min(0).long())
    valid = indices >= 0
    assert torch.equal(gathered[valid], selected[valid])


def test_slots_beyond_the_visible_prefix_are_invalid():
    generator = torch.Generator(device="cuda")
    generator.manual_seed(SEED)
    values = torch.rand(2, 5, device="cuda", generator=generator)
    seq_lens = torch.tensor([4, 2], device="cuda", dtype=torch.int32)
    indices, selected = binding.indexer_topk(input_values=values, seq_lens=seq_lens, top_k=4)
    assert torch.equal((indices >= 0).sum(dim=-1), seq_lens)
    assert (indices[0] >= 0).all()
    assert torch.equal(indices[1, 2:], torch.tensor([-1, -1], device="cuda", dtype=torch.int32))
    assert torch.isinf(selected[1, 2:]).all()
    assert torch.isfinite(selected[1, :2]).all()


def test_rejects_a_zero_top_k():
    # The binding allocates the [rows, top_k] outputs itself, so a negative top_k fails in torch
    # with a negative-dimension error before the SDK's "top_k must be positive" is reached; only
    # top_k = 0, which makes the outputs empty, can exercise the SDK's check.
    values, seq_lens = values_and_lengths()
    with pytest.raises(RuntimeError, match="top_k must be positive"):
        binding.indexer_topk(input_values=values, seq_lens=seq_lens, top_k=0)


@pytest.mark.parametrize("next_n", [0, -2])
def test_rejects_a_non_positive_next_n(next_n):
    values, seq_lens = values_and_lengths()
    with pytest.raises(RuntimeError, match="next_n must be positive"):
        binding.indexer_topk(input_values=values, seq_lens=seq_lens, top_k=4, next_n=next_n)


def test_rejects_a_seq_lens_too_short_for_the_rows():
    generator = torch.Generator(device="cuda")
    generator.manual_seed(SEED)
    values = torch.rand(6, 8, device="cuda", generator=generator)
    seq_lens = torch.tensor([2], device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="seq_lens holds 1 entries but 6 requests need 6"):
        binding.indexer_topk(input_values=values, seq_lens=seq_lens, top_k=4)


@pytest.mark.parametrize(
    "name, dtype, message",
    [("input_values", torch.int32, "input_values must be FP32"), ("seq_lens", torch.int64, "seq_lens must be INT32")],
)
def test_rejects_inputs_of_the_wrong_dtype(name, dtype, message):
    values, seq_lens = values_and_lengths()
    arguments = {"input_values": values, "seq_lens": seq_lens}
    arguments[name] = arguments[name].to(dtype)
    with pytest.raises(RuntimeError, match=message):
        binding.indexer_topk(input_values=arguments["input_values"], seq_lens=arguments["seq_lens"], top_k=4)


@pytest.mark.parametrize("name", ["input_values", "seq_lens"])
def test_rejects_inputs_of_the_wrong_rank(name):
    values, seq_lens = values_and_lengths()
    arguments = {"input_values": values, "seq_lens": seq_lens}
    arguments[name] = arguments[name][0] if name == "input_values" else seq_lens[:, None]
    with pytest.raises(RuntimeError, match=f"{name} must be"):
        binding.indexer_topk(input_values=arguments["input_values"], seq_lens=arguments["seq_lens"], top_k=4)


def test_rejects_values_without_columns():
    generator = torch.Generator(device="cuda")
    generator.manual_seed(SEED)
    values = torch.rand(4, 0, device="cuda", generator=generator)
    seq_lens = torch.tensor([0, 0, 0, 0], device="cuda", dtype=torch.int32)
    with pytest.raises(RuntimeError, match="input_values must hold at least one column"):
        binding.indexer_topk(input_values=values, seq_lens=seq_lens, top_k=4)


@pytest.mark.parametrize("call_layer", [False, True])
def test_rejects_cpu_tensors(call_layer):
    values, seq_lens = values_and_lengths()
    values, seq_lens = values.cpu(), seq_lens.cpu()
    with pytest.raises(ValueError, match="cuda device"):
        if call_layer:
            layer.indexer_top_k_wrapper(values, seq_lens, 4)
        else:
            binding.indexer_topk(input_values=values, seq_lens=seq_lens, top_k=4)


def test_binding_rejects_non_contiguous_tensors():
    values, seq_lens = values_and_lengths()
    with pytest.raises(ValueError, match="non-contiguous"):
        binding.indexer_topk(input_values=values.t(), seq_lens=seq_lens, top_k=4)


def test_layer_accepts_non_contiguous_values():
    wide = torch.rand(5, 34, device="cuda")
    values = wide[:, ::2]
    assert not values.is_contiguous()
    result = layer.indexer_top_k_wrapper(values, torch.full((5,), 17, device="cuda", dtype=torch.int32), 4)
    assert result["indices"].shape == (5, 4)
    assert result["values"].shape == (5, 4)


def test_runs_on_a_non_default_stream():
    values, seq_lens = values_and_lengths()
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        result = layer.indexer_top_k_wrapper(values, seq_lens, 4)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    assert result["indices"].shape == (5, 4)
    assert result["indices"].dtype == torch.int32
    assert result["values"].dtype == torch.float32
