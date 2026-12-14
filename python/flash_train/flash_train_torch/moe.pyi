from collections.abc import Sequence
from enum import Enum

import torch
import torch.distributed

class WeightLayout(Enum):
    """Dimension order of an expert weight, outermost first."""

    EKN = 0
    ENK = 1

class InputLayout(Enum):
    """Dimension order of an input, outermost first."""

    MK = 0
    KM = 1

class OutputLayout(Enum):
    """Dimension order of an output, outermost first."""

    MN = 0
    NM = 1

def ag_group_gemm(
    input: torch.Tensor,
    weight: torch.Tensor,
    routing: torch.Tensor,
    *,
    etp_group: torch.distributed.ProcessGroup | None = ...,
    capacity_m: int | None = ...,
    weight_layout: WeightLayout | None = ...,
    input_layout: InputLayout | None = ...,
    output_layout: OutputLayout | None = ...,
    rank_m_sizes: Sequence[int] | None = ...,
    out: torch.Tensor | None = ...,
    stream: torch.cuda.Stream | None = ...,
) -> torch.Tensor:
    """Collective on every rank: AllGather + grouped GEMM.

    input is this rank's tokens [rows,K] and routing is its [rows,topk] expert ids, -1 for a dropped choice.
    weight is the first GEMM of every expert, EKN [E,K,N_local] or ENK [E,N_local,K]. Returns [M*topk,N_local]
    whose row t*topk+c is token t's c-th choice, t counted over the whole group in rank order. rank_m_sizes
    lists each rank's token count, the same on every rank; omitted means an equal count on every rank.

    Every layout is derived from the shapes and must be given only where they are ambiguous, a square weight or
    a square activation. etp_group is the default process group when omitted and must use Gloo. The calls on one
    ETP group share buffers on the device of input: a call uses the smallest one that holds it, otherwise a new
    one is made for capacity_m tokens, or for the call's own size when omitted, and the buffers no rank uses any
    more are released.

    One thread at a time uses the buffers of an ETP group and device: a call that finds them in use fails at
    once, before its first collective. A later call on another stream waits on the device for the work an earlier
    call left running.
    """
    ...

def group_gemm_combine_rs(
    input: torch.Tensor,
    weight: torch.Tensor,
    routing: torch.Tensor,
    expert_weight: torch.Tensor,
    *,
    etp_group: torch.distributed.ProcessGroup | None = ...,
    capacity_m: int | None = ...,
    weight_layout: WeightLayout | None = ...,
    input_layout: InputLayout | None = ...,
    output_layout: OutputLayout | None = ...,
    rank_m_sizes: Sequence[int] | None = ...,
    out: torch.Tensor | None = ...,
    stream: torch.cuda.Stream | None = ...,
) -> torch.Tensor:
    """Collective on every rank: grouped GEMM + weighted combine + ReduceScatter.

    input is [M*topk,K_local] in the row order of ag_group_gemm and weight is the second GEMM of every expert,
    EKN [E,K_local,N] or ENK [E,N,K_local]; routing and expert_weight are this rank's [rows,topk]. Returns this
    rank's [rows,N]. rank_m_sizes lists each rank's token count, the same on every rank; omitted means an equal
    count on every rank.

    Every layout is derived from the shapes and must be given only where they are ambiguous, a square weight or
    a square activation. etp_group is the default process group when omitted and must use Gloo. The calls on one
    ETP group share buffers on the device of input: a call uses the smallest one that holds it, otherwise a new
    one is made, for capacity_m tokens or else for the rank count times the largest token count of the group,
    and the buffers no rank uses any more are released.

    One thread at a time uses the buffers of an ETP group and device: a call that finds them in use fails at
    once, before its first collective. A later call on another stream waits on the device for the work an earlier
    call left running.
    """
    ...
