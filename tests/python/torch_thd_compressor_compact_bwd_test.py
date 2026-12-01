# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Compare THD compressor gradients with the Torch reference."""

import pytest
import torch

from flash_train.torch import DSA

pytestmark = pytest.mark.skipif(
    torch.version.hip is None or not torch.cuda.is_available(),
    reason="no visible HCU device",
)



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
def test_compact_backward_matches_reference(ratio, lookback, rows, rank, prefix, dtype):
    capacity = (rows + lookback + ratio - 1) // ratio + 3
    generator = torch.Generator(device="cuda").manual_seed(31)
    hidden = torch.empty((rows, 2, 17), device="cuda", dtype=dtype, requires_grad=True)
    halo = torch.empty((lookback, 2, 17), device="cuda", dtype=dtype, requires_grad=True)
    start = rank * rows
    sources = [
        first + token - start + lookback
        for seq_start, seq_stop in zip(prefix, prefix[1:])
        if seq_start < start + rows and seq_stop > start
        for first in range(seq_start, seq_stop - ratio + 1, ratio)
        if start - lookback <= first and first + ratio <= start + rows
        for token in range(ratio)
    ]
    src = torch.tensor(sources, dtype=torch.long, device="cuda")
    gathered = torch.cat((halo, hidden)).index_select(0, src)
    grad = torch.randn((capacity * ratio, 17, 2), device="cuda", generator=generator).to(dtype).transpose(1, 2)
    expected_hidden, expected_halo = torch.autograd.grad(gathered, (hidden, halo), grad[:len(sources)])
    compact_prefix = torch.tensor(prefix, dtype=torch.int32, device="cuda")
    actual_hidden = torch.empty_like(hidden)
    actual_halo = torch.empty_like(halo)
    DSA.launch_compressor_input_compact_backward(
        grad, compact_prefix, start, ratio, lookback, out=(actual_hidden, actual_halo),
    )
    torch.testing.assert_close(actual_hidden, expected_hidden, rtol=0, atol=0)
    torch.testing.assert_close(actual_halo, expected_halo, rtol=0, atol=0)


def test_compact_backward_writes_preallocated_buffers():
    cu = torch.tensor([0, 0, 3, 11, 11, 17], dtype=torch.int32, device="cuda")
    n_seq, global_start, l_local = 5, 6, 6
    ratio, d_comp, d_window, compact_len, row_width = 2, 1, 3, 10, 5
    grad_compact = torch.arange(1, 1 + compact_len * row_width, dtype=torch.float32)
    grad_compact = grad_compact.reshape(compact_len, row_width)
    grad_hidden = torch.full((l_local, row_width), -99.0, device="cuda")
    grad_halo = torch.full((d_window, row_width), -99.0, device="cuda")
    result = DSA.compressor_input_compact_bwd(
        grad_compact.cuda(), grad_hidden, grad_halo, cu, n_seq, global_start, l_local,
        ratio, d_comp, d_window, compact_len, row_width, l_local + d_window, None,
    )
    assert result is None
    expected_hidden = torch.zeros((l_local, row_width))
    expected_halo = torch.zeros((d_window, row_width))
    expected_hidden[:5] = grad_compact[1:6]
    expected_halo[-1] = grad_compact[0]
    torch.testing.assert_close(grad_hidden.cpu(), expected_hidden, rtol=0, atol=0)
    torch.testing.assert_close(grad_halo.cpu(), expected_halo, rtol=0, atol=0)


def test_compact_backward_graph_replay_uses_device_prefix():
    prefix = torch.tensor([0, 9, 16], dtype=torch.int32, device="cuda")
    grad = torch.arange(30, dtype=torch.float32, device="cuda").reshape(10, 1, 3)

    def run():
        out = (grad.new_empty((8, 1, 3)), grad.new_empty((2, 1, 3)))
        DSA.launch_compressor_input_compact_backward(grad, prefix, 8, 2, 2, out=out)
        return out

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = run()
    prefix.copy_(torch.tensor([0, 13, 16], dtype=prefix.dtype, device="cuda"))
    grad.add_(1)
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graph.replay()
        for got, expected in zip(captured, run(), strict=True):
            torch.testing.assert_close(got, expected, rtol=0, atol=0)
