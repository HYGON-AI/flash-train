# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Forward-only, single-node MoE operators with raw NN/NT weights."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.distributed as distributed

from .das_train_ops_torch import _AGDispatchGroupGemm, _GroupGemmCombineRS


class AGDispatchGroupGemm(_AGDispatchGroupGemm):
    """AllGather + dispatch + grouped GEMM; NN weights [E,K,N_local], NT weights [E,N_local,K].

    The first forward creates the operator, which is collective on every rank, and fixes the shape
    it sees. A capacity_m of 0 takes that call's M as the capacity.
    """

    def __init__(self, *, process_group: distributed.ProcessGroup | None = None,
                 device: torch.device | str | int | None = None, capacity_m: int = 0,
                 route: str = "ag_nn_ring_chunk") -> None:
        super().__init__(process_group=process_group, device=device, capacity_m=capacity_m, route=route)

    def forward(self, input: torch.Tensor, weight: torch.Tensor, routing: torch.Tensor, *,
                rank_m_sizes: Sequence[int] | None = None, out: torch.Tensor | None = None,
                stream: torch.cuda.Stream | None = None, weight_version: int | None = None,
                routing_version: int | None = None) -> torch.Tensor:
        return self.execute(input, weight, routing, rank_m_sizes=rank_m_sizes, out=out, stream=stream,
                            weight_version=weight_version, routing_version=routing_version)

    __call__ = forward


class GroupGemmCombineRS(_GroupGemmCombineRS):
    """Grouped GEMM + weighted combine + ReduceScatter; NN [E,K_local,N], NT [E,N,K_local].

    The first forward creates the operator, which is collective on every rank, and fixes the shape
    it sees. A capacity_m of 0 takes that call's M as the capacity.
    """

    def __init__(self, *, process_group: distributed.ProcessGroup | None = None,
                 device: torch.device | str | int | None = None, capacity_m: int = 0, route: str = "rs_nn",
                 n_chunks: int = 0) -> None:
        super().__init__(process_group=process_group, device=device, capacity_m=capacity_m, route=route,
                         n_chunks=n_chunks)

    def forward(self, input: torch.Tensor, weight: torch.Tensor, routing: torch.Tensor,
                expert_weight: torch.Tensor, *, rank_m_sizes: Sequence[int] | None = None,
                out: torch.Tensor | None = None, stream: torch.cuda.Stream | None = None,
                weight_version: int | None = None, routing_version: int | None = None) -> torch.Tensor:
        return self.execute(input, weight, routing, expert_weight, rank_m_sizes=rank_m_sizes, out=out, stream=stream,
                            weight_version=weight_version, routing_version=routing_version)

    __call__ = forward
