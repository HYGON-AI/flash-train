# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0

"""Forward-only, single-node MoE operators with raw NN/NT weights."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.distributed as distributed

from .das_train_ops_torch import _AGDispatchGroupGemm, _GroupGemmCombineRS


class AGDispatchGroupGemm(_AGDispatchGroupGemm):
    """AllGather + dispatch + grouped GEMM; NN weights [E,K,N_local], NT weights [E,N_local,K]."""

    def __init__(self, m_dim: int, n_dim: int, k_dim: int, num_experts: int, *, topk: int = 1, capacity_m: int = 0,
                 route: str = "ag_nn_ring_chunk", rank_m_sizes: Sequence[int] | None = None,
                 process_group: distributed.ProcessGroup | None = None,
                 device: torch.device | str | int | None = None) -> None:
        super().__init__(m_dim, n_dim, k_dim, num_experts, topk=topk, capacity_m=capacity_m, route=route,
                         rank_m_sizes=rank_m_sizes, process_group=process_group, device=device)

    def forward(self, input: torch.Tensor, weight: torch.Tensor, routing: torch.Tensor, *, out: torch.Tensor | None = None,
                stream: torch.cuda.Stream | None = None, weight_version: int | None = None,
                routing_version: int | None = None) -> torch.Tensor:
        return self.execute(input, weight, routing, out=out, stream=stream, weight_version=weight_version,
                            routing_version=routing_version)

    __call__ = forward


class GroupGemmCombineRS(_GroupGemmCombineRS):
    """Grouped GEMM + weighted combine + ReduceScatter; NN [E,K_local,N], NT [E,N,K_local]."""

    def __init__(self, m_dim: int, n_dim: int, k_dim: int, num_experts: int, *, topk: int = 1, capacity_m: int = 0,
                 route: str = "rs_nn", rank_m_sizes: Sequence[int] | None = None,
                 process_group: distributed.ProcessGroup | None = None,
                 device: torch.device | str | int | None = None, n_chunks: int = 0) -> None:
        super().__init__(m_dim, n_dim, k_dim, num_experts, topk=topk, capacity_m=capacity_m, route=route,
                         rank_m_sizes=rank_m_sizes, process_group=process_group, device=device, n_chunks=n_chunks)

    def forward(self, input: torch.Tensor, weight: torch.Tensor, routing: torch.Tensor, expert_weight: torch.Tensor, *,
                out: torch.Tensor | None = None, stream: torch.cuda.Stream | None = None,
                weight_version: int | None = None, routing_version: int | None = None) -> torch.Tensor:
        return self.execute(input, weight, routing, expert_weight, out=out, stream=stream, weight_version=weight_version,
                            routing_version=routing_version)

    __call__ = forward
