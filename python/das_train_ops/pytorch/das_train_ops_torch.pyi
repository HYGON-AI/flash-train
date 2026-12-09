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


class AGDispatchGroupGemm:
    """AllGather + dispatch + grouped GEMM over the process group; EKN weights [E_local,K,N],
    ENK weights [E_local,N,K]."""

    def __init__(self, *, process_group: distributed.ProcessGroup | None = ..., capacity_m: int,
                 etp_size: int | None = ..., num_experts: int, topk: int, k_dim: int, n_dim: int,
                 weight_layout: TensorLayout) -> None:
        """Collective on every rank: allocates the buffer on the current device.

        capacity_m bounds the token count of the whole group and grows when a call exceeds it. Group ranks
        r // etp_size form a position and share the num_experts // (world_size // etp_size) experts starting
        at that position's index; omitted, all ranks form one position and hold all num_experts experts.
        """

    @property
    def capacity_m(self) -> int: ...

    def forward(self, input: torch.Tensor, weight: torch.Tensor, routing: torch.Tensor, *,
                input_layout: TensorLayout | None = ..., output_layout: TensorLayout | None = ...,
                rank_m_sizes: Sequence[int] | None = ..., out: torch.Tensor | None = ...,
                stream: torch.cuda.Stream | None = ...) -> torch.Tensor:
        """Collective on every rank: a changed M updates the partition, a larger M grows the buffer.

        input is this rank's tokens [rows,K] and routing is its [rows,topk] expert ids, -1 for a dropped
        choice. Returns [M*topk,N] whose row t*topk+c is token t's c-th choice, t counted over the whole
        group in rank order. rank_m_sizes lists each rank's token count, the same on every rank; omitted
        means an equal count on every rank.
        """

    def __call__(self, input: torch.Tensor, weight: torch.Tensor, routing: torch.Tensor, *,
                 input_layout: TensorLayout | None = ..., output_layout: TensorLayout | None = ...,
                 rank_m_sizes: Sequence[int] | None = ..., out: torch.Tensor | None = ...,
                 stream: torch.cuda.Stream | None = ...) -> torch.Tensor:
        """Collective on every rank: a changed M updates the partition, a larger M grows the buffer.

        input is this rank's tokens [rows,K] and routing is its [rows,topk] expert ids, -1 for a dropped
        choice. Returns [M*topk,N] whose row t*topk+c is token t's c-th choice, t counted over the whole
        group in rank order. rank_m_sizes lists each rank's token count, the same on every rank; omitted
        means an equal count on every rank.
        """


class GroupGemmCombineRS:
    """Grouped GEMM + weighted combine + ReduceScatter over the process group; EKN [E_local,K_local,N],
    ENK [E_local,N,K_local]."""

    def __init__(self, *, process_group: distributed.ProcessGroup | None = ..., capacity_m: int,
                 etp_size: int | None = ..., num_experts: int, topk: int, k_dim: int, n_dim: int,
                 weight_layout: TensorLayout) -> None:
        """Collective on every rank: allocates the buffer on the current device.

        capacity_m bounds the token count of the whole group and grows when a call exceeds it. Group ranks
        r // etp_size form a position and share the num_experts // (world_size // etp_size) experts starting
        at that position's index; omitted, all ranks form one position and hold all num_experts experts.
        """

    @property
    def capacity_m(self) -> int: ...

    def forward(self, input: torch.Tensor, weight: torch.Tensor, routing: torch.Tensor,
                expert_weight: torch.Tensor, *, input_layout: TensorLayout | None = ...,
                output_layout: TensorLayout | None = ..., rank_m_sizes: Sequence[int] | None = ...,
                out: torch.Tensor | None = ..., stream: torch.cuda.Stream | None = ...) -> torch.Tensor:
        """Collective on every rank: a changed M updates the partition, a larger M grows the buffer.

        input is [M*topk,K_local] in the row order of AGDispatchGroupGemm; routing and expert_weight are
        this rank's [rows,topk]. Returns this rank's [rows,N].
        """

    def __call__(self, input: torch.Tensor, weight: torch.Tensor, routing: torch.Tensor,
                 expert_weight: torch.Tensor, *, input_layout: TensorLayout | None = ...,
                 output_layout: TensorLayout | None = ..., rank_m_sizes: Sequence[int] | None = ...,
                 out: torch.Tensor | None = ..., stream: torch.cuda.Stream | None = ...) -> torch.Tensor:
        """Collective on every rank: a changed M updates the partition, a larger M grows the buffer.

        input is [M*topk,K_local] in the row order of AGDispatchGroupGemm; routing and expert_weight are
        this rank's [rows,topk]. Returns this rank's [rows,N].
        """


class A2ADispatchGroupGemm:
    """All-to-All dispatch + grouped GEMM: a token goes to every rank that holds its expert.

    Group ranks r // etp_size form a position and share the num_experts // (world_size // etp_size)
    experts starting at that position's index. EKN weights [E_local,K,N], ENK weights [E_local,N,K].
    """

    def __init__(self, *, process_group: distributed.ProcessGroup | None = ..., capacity_m: int,
                 etp_size: int, num_experts: int, topk: int, k_dim: int, n_dim: int,
                 weight_layout: TensorLayout) -> None:
        """capacity_m bounds the token count of the whole group and grows when a call exceeds it; a padded
        call returns capacity_m*topk rows.
        """

    @property
    def capacity_m(self) -> int: ...

    def forward(self, input: torch.Tensor, weight: torch.Tensor, routing: torch.Tensor, *,
                padded: bool = ..., out: torch.Tensor | None = ..., stream: torch.cuda.Stream | None = ...
                ) -> torch.Tensor:
        """Not implemented yet. Collective on every rank: input is this rank's tokens [rows,K] and routing
        is its [rows,topk] expert ids. Returns the received rows [rows,N], a count that depends on routing
        and is read back from the device once. padded=True returns [capacity_m*topk,N] instead, with 0 in the
        rows no expert received, and reads nothing back, so the call can be captured in a CUDA graph; out is
        only valid with padded=True.
        """

    def __call__(self, input: torch.Tensor, weight: torch.Tensor, routing: torch.Tensor, *,
                 padded: bool = ..., out: torch.Tensor | None = ..., stream: torch.cuda.Stream | None = ...
                 ) -> torch.Tensor:
        """Not implemented yet. Collective on every rank: input is this rank's tokens [rows,K] and routing
        is its [rows,topk] expert ids. Returns the received rows [rows,N], a count that depends on routing
        and is read back from the device once. padded=True returns [capacity_m*topk,N] instead, with 0 in the
        rows no expert received, and reads nothing back, so the call can be captured in a CUDA graph; out is
        only valid with padded=True.
        """


class GroupGemmCombineRSA2A:
    """Grouped GEMM + weighted combine + ReduceScatter within a position + All-to-All back to the ranks
    that hold the tokens; EKN [E_local,K_local,N], ENK [E_local,N,K_local]."""

    def __init__(self, *, process_group: distributed.ProcessGroup | None = ..., capacity_m: int,
                 etp_size: int, num_experts: int, topk: int, k_dim: int, n_dim: int,
                 weight_layout: TensorLayout) -> None:
        """capacity_m bounds the token count of the whole group and grows when a call exceeds it; a padded
        call returns capacity_m*topk rows.
        """

    @property
    def capacity_m(self) -> int: ...

    def forward(self, input: torch.Tensor, weight: torch.Tensor, routing: torch.Tensor,
                expert_weight: torch.Tensor, *, padded: bool = ..., out: torch.Tensor | None = ...,
                stream: torch.cuda.Stream | None = ...) -> torch.Tensor:
        """Not implemented yet. Collective on every rank: returns this rank's [rows,N]. padded=True takes the
        [capacity_m*topk,K] rows A2ADispatchGroupGemm returns with padded=True and reads nothing back.
        """

    def __call__(self, input: torch.Tensor, weight: torch.Tensor, routing: torch.Tensor,
                 expert_weight: torch.Tensor, *, padded: bool = ..., out: torch.Tensor | None = ...,
                 stream: torch.cuda.Stream | None = ...) -> torch.Tensor:
        """Not implemented yet. Collective on every rank: returns this rank's [rows,N]. padded=True takes the
        [capacity_m*topk,K] rows A2ADispatchGroupGemm returns with padded=True and reads nothing back.
        """
