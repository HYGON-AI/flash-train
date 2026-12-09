# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from flash_train.torch import DSA, indexer_top_k_thd_chunked, indexer_topk_thd

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="no visible HCU device"
)

requires_hip = pytest.mark.skipif(torch.version.hip is None, reason="chunked THD indexer requires HIP")

SHAPE_GRID = [(3, 17, 2), (7, 33, 4), (33, 64, 8)]


@pytest.mark.parametrize("shape", SHAPE_GRID)
def test_matches_torch(shape):
    rows, columns, top_k = shape
    generator = torch.Generator(device="cuda").manual_seed(7)
    # Distinct values avoid imposing a tie-breaking rule on equal elements.
    values = torch.stack(
        [
            torch.randperm(columns, device="cuda", generator=generator).float()
            for _ in range(rows)
        ]
    )
    cu_q = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    cu_k = torch.tensor([0, columns], device="cuda", dtype=torch.int32)
    valid = (
        torch.arange(columns, device="cuda")[None]
        <= torch.arange(rows, device="cuda")[:, None]
    )
    masked = values.masked_fill(~valid, -torch.inf)
    expected_values, expected_indices = masked.topk(top_k, sorted=True)
    expected_indices = expected_indices.masked_fill(
        torch.isneginf(expected_values), -1
    ).to(torch.int32)
    actual_indices, actual_values = indexer_topk_thd(
        values, cu_q, cu_k, 1, top_k, order_values=True
    )
    torch.testing.assert_close(actual_indices, expected_indices, rtol=0, atol=0)
    torch.testing.assert_close(actual_values, expected_values, rtol=0, atol=0)


@requires_hip
@pytest.mark.parametrize("width,ratio", [(16385, 2), (257, 1)])
@pytest.mark.parametrize("return_softmax", [False, True])
def test_chunked_thd_matches_full_scores(width, ratio, return_softmax):
    torch.manual_seed(20)
    q = torch.randint(-2, 3, (11, 3, 16), device="cuda").to(torch.bfloat16)
    k = torch.randint(-2, 3, (width + 23, 16), device="cuda").to(torch.bfloat16)
    w = torch.ones(q.shape[:2], dtype=q.dtype, device=q.device)
    w[8] = torch.nan
    cu_q = torch.tensor([0, 4, 4, 8, 10], dtype=torch.int32, device=q.device)
    cu_k = torch.tensor([0, width, width, width + 11, width + 23],
                        dtype=torch.int32, device=q.device)
    offsets = torch.tensor([ratio * width - 3, 0, -1, 4], dtype=torch.int32, device=q.device)
    topk = 31
    output, lengths, probs = indexer_top_k_thd_chunked(
        q, k, w, topk=topk, ratio=ratio, cu_seqlens_q=cu_q,
        cu_seqlens_kv=cu_k, max_seqlen_kv=width, q_causal_offsets=offsets,
        return_softmax=return_softmax, deterministic=True, max_score_bytes=width * 32,
    )

    # Native full score reference with independent CPU causal lengths.
    scores = DSA.indexer_forward_wrapper(
        q, k.unsqueeze(1), w, ratio=ratio, cu_seqlens_q=cu_q, cu_seqlens_kv=cu_k,
        max_seqlen_q=4, max_seqlen_kv=width, q_causal_offsets=offsets,
    )["scores"]
    visible = [
        min(width, (ratio * width - 3 + row + 1) // ratio) for row in range(4)
    ] + [
        min(11, row // ratio) for row in range(4)
    ] + [
        min(12, (4 + row + 1) // ratio) for row in range(2)
    ] + [0]
    visible = torch.tensor(visible, device=q.device)
    scores = scores.masked_fill(torch.arange(width, device=q.device) >= visible[:, None], -torch.inf)
    values, ids = scores.sort(dim=-1, descending=True, stable=True)
    values, ids = values[:, :topk], ids[:, :topk].int()
    valid = values.isfinite()
    ids = ids.masked_fill(~valid, -1)
    torch.testing.assert_close(lengths, valid.sum(dim=-1, dtype=torch.int32), atol=0, rtol=0)
    if return_softmax:
        torch.testing.assert_close(output, ids, atol=0, rtol=0)
        logits = values.masked_fill(~valid, -torch.inf)
        logits = logits.masked_fill(~valid.any(dim=-1, keepdim=True), 0)
        expected = logits.softmax(dim=-1).masked_fill(~valid, 0)
        torch.testing.assert_close(probs, expected, atol=0, rtol=0)
    else:
        assert probs is None
        torch.testing.assert_close(output.sort(-1).values, ids.sort(-1).values, atol=0, rtol=0)


@requires_hip
def test_chunked_thd_graph_replays_changed_causal_offsets():
    torch.manual_seed(52)
    q = torch.randn((7, 3, 16), dtype=torch.bfloat16, device="cuda")
    k = torch.randn((24, 16), dtype=q.dtype, device=q.device)
    w = torch.ones(q.shape[:2], dtype=q.dtype, device=q.device)
    cu_q = torch.tensor([0, 4, 7], dtype=torch.int32, device=q.device)
    cu_k = torch.tensor([0, 12, 24], dtype=torch.int32, device=q.device)
    offsets = torch.tensor([3, 2], dtype=torch.int32, device=q.device)

    def run():
        return indexer_top_k_thd_chunked(
            q, k, w, topk=14, ratio=1, cu_seqlens_q=cu_q, cu_seqlens_kv=cu_k,
            max_seqlen_kv=12, q_causal_offsets=offsets, return_softmax=True, max_score_bytes=96,
        )

    warmup_stream = torch.cuda.Stream()
    with torch.cuda.stream(warmup_stream):
        run()
    torch.cuda.current_stream().wait_stream(warmup_stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=warmup_stream):
        captured = run()
    offsets.zero_()
    cu_q[1].fill_(2)
    graph.replay()
    expected = run()
    for actual, reference in zip(captured, expected):
        torch.testing.assert_close(actual, reference, atol=0, rtol=0)
    assert (captured[0][:, -2:] == -1).all()
    assert (captured[2][:, -2:] == 0).all()


@requires_hip
@pytest.mark.parametrize("return_softmax", [False, True])
def test_global_determinism_breaks_narrow_score_ties_by_column(return_softmax):
    # At the radix/streaming boundary, equal values may otherwise be
    # emitted in atomic reservation order rather than by increasing column.
    width, rows, heads, dim, topk = 16384, 7, 32, 128, 512
    q = torch.zeros((rows, heads, dim), dtype=torch.bfloat16, device="cuda")
    k = torch.zeros((width, dim), dtype=q.dtype, device=q.device)
    w = torch.ones(q.shape[:2], dtype=q.dtype, device=q.device)
    prefix_q = torch.tensor([0, rows], dtype=torch.int32, device=q.device)
    prefix_k = torch.tensor([0, width], dtype=torch.int32, device=q.device)
    offsets = torch.tensor([width - 1], dtype=torch.int32, device=q.device)
    previous = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        for _ in range(2):
            indices, counts, probs = indexer_top_k_thd_chunked(
                q, k, w, topk=topk, ratio=1, cu_seqlens_q=prefix_q, cu_seqlens_kv=prefix_k,
                max_seqlen_kv=width, q_causal_offsets=offsets, return_softmax=return_softmax,
                max_score_bytes=width * 16 * 3,
            )
            expected = torch.arange(topk, dtype=torch.int32, device=q.device).expand(rows, -1)
            assert torch.equal(indices, expected)
            assert (counts == topk).all()
            if return_softmax:
                assert torch.equal(probs, torch.full_like(probs, 1 / topk))
            else:
                assert probs is None
    finally:
        torch.use_deterministic_algorithms(previous, warn_only=warn_only)
