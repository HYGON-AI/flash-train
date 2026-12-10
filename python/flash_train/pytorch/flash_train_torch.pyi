from collections.abc import Sequence
from enum import Enum

import torch
import torch.distributed as distributed

class TensorLayout(Enum):
    """Dimension order of a tensor, outermost first."""

    EKN = 0
    ENK = 1
    MK = 2
    KM = 3
    MN = 4
    NM = 5

def ag_group_gemm(input: torch.Tensor, weight: torch.Tensor, routing: torch.Tensor, *,
                  etp_group: distributed.ProcessGroup | None = ..., capacity_m: int | None = ...,
                  weight_layout: TensorLayout | None = ..., input_layout: TensorLayout | None = ...,
                  output_layout: TensorLayout | None = ..., rank_m_sizes: Sequence[int] | None = ...,
                  out: torch.Tensor | None = ..., stream: torch.cuda.Stream | None = ...) -> torch.Tensor:
    """Collective on every rank: AllGather + grouped GEMM.

    input is this rank's tokens [rows,K] and routing is its [rows,topk] expert ids, -1 for a dropped choice.
    weight is the first GEMM of every expert, EKN [E,K,N_local] or ENK [E,N_local,K]. Returns [M*topk,N_local]
    whose row t*topk+c is token t's c-th choice, t counted over the whole group in rank order. rank_m_sizes
    lists each rank's token count, the same on every rank; omitted means an equal count on every rank.

    Every layout is derived from the shapes and must be given only where they are ambiguous, a square weight or
    a square activation. etp_group is the default process group when omitted. The calls on one ETP group share
    a buffer on the current device; capacity_m is its initial token capacity, taken from the first call when
    omitted, and it grows when a call exceeds it.
    """

def group_gemm_combine_rs(input: torch.Tensor, weight: torch.Tensor, routing: torch.Tensor,
                          expert_weight: torch.Tensor, *, etp_group: distributed.ProcessGroup | None = ...,
                          capacity_m: int | None = ..., weight_layout: TensorLayout | None = ...,
                          input_layout: TensorLayout | None = ..., output_layout: TensorLayout | None = ...,
                          rank_m_sizes: Sequence[int] | None = ..., out: torch.Tensor | None = ...,
                          stream: torch.cuda.Stream | None = ...) -> torch.Tensor:
    """Collective on every rank: grouped GEMM + weighted combine + ReduceScatter.

    input is [M*topk,K_local] in the row order of ag_group_gemm and weight is the second GEMM of every expert,
    EKN [E,K_local,N] or ENK [E,N,K_local]; routing and expert_weight are this rank's [rows,topk]. Returns this
    rank's [rows,N]. rank_m_sizes lists each rank's token count, the same on every rank; omitted means an equal
    count on every rank.

    Every layout is derived from the shapes and must be given only where they are ambiguous, a square weight or
    a square activation. etp_group is the default process group when omitted. The calls on one ETP group share
    a buffer on the current device; capacity_m is its initial token capacity, taken from the first call when
    omitted, and it grows when a call exceeds it.
    """
