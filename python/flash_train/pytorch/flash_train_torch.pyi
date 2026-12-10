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


class DispatchGroupGemm:
    """Dispatch + grouped GEMM: a token row reaches every rank that holds its expert; EKN weights
    [E_local,K,N], ENK weights [E_local,N,K]."""

    def __init__(self, *, process_group: distributed.ProcessGroup | None = ..., capacity_m: int,
                 etp_size: int | None = ..., num_experts: int, topk: int, k_dim: int, n_dim: int,
                 weight_layout: TensorLayout) -> None:
        """Collective on every rank: allocates the buffer on the current device.

        capacity_m bounds the token count of the whole group and grows when a call exceeds it; a padded call
        cannot see that count, so its caller keeps it within capacity_m. Group ranks r // etp_size form a
        position and share the num_experts // (world_size // etp_size) experts starting at that position's
        index; omitted, all ranks form one position and hold all num_experts experts.
        """

    @property
    def capacity_m(self) -> int: ...

    def forward(self, input: torch.Tensor, weight: torch.Tensor, routing: torch.Tensor, *,
                padded: bool = ..., input_layout: TensorLayout | None = ...,
                output_layout: TensorLayout | None = ..., out: torch.Tensor | None = ...,
                stream: torch.cuda.Stream | None = ...) -> torch.Tensor:
        """Collective on every rank: input is this rank's tokens [rows,K] and routing is its [rows,topk]
        expert ids, -1 for a dropped choice. Returns the rows of this position's experts [n,N], grouped by
        expert; n depends on routing and is read back from the device once. padded=True returns
        [capacity_m*topk,N] instead, those rows first and 0 after them, and reads nothing back, so the call
        can be captured in a CUDA graph; out is only valid with padded=True.
        """

    def __call__(self, input: torch.Tensor, weight: torch.Tensor, routing: torch.Tensor, *,
                 padded: bool = ..., input_layout: TensorLayout | None = ...,
                 output_layout: TensorLayout | None = ..., out: torch.Tensor | None = ...,
                 stream: torch.cuda.Stream | None = ...) -> torch.Tensor:
        """Collective on every rank: input is this rank's tokens [rows,K] and routing is its [rows,topk]
        expert ids, -1 for a dropped choice. Returns the rows of this position's experts [n,N], grouped by
        expert; n depends on routing and is read back from the device once. padded=True returns
        [capacity_m*topk,N] instead, those rows first and 0 after them, and reads nothing back, so the call
        can be captured in a CUDA graph; out is only valid with padded=True.
        """


class GroupGemmCombine:
    """Grouped GEMM + combine: the rows of a token return to the rank that holds it and are summed over
    topk with their routing weights; EKN [E_local,K_local,N], ENK [E_local,N,K_local]."""

    def __init__(self, *, process_group: distributed.ProcessGroup | None = ..., capacity_m: int,
                 etp_size: int | None = ..., num_experts: int, topk: int, k_dim: int, n_dim: int,
                 weight_layout: TensorLayout) -> None:
        """Collective on every rank: allocates the buffer on the current device.

        capacity_m bounds the token count of the whole group and grows when a call exceeds it; a padded call
        cannot see that count, so its caller keeps it within capacity_m. Group ranks r // etp_size form a
        position and share the num_experts // (world_size // etp_size) experts starting at that position's
        index; omitted, all ranks form one position and hold all num_experts experts.
        """

    @property
    def capacity_m(self) -> int: ...

    def forward(self, input: torch.Tensor, weight: torch.Tensor, routing: torch.Tensor,
                expert_weight: torch.Tensor, *, input_layout: TensorLayout | None = ...,
                output_layout: TensorLayout | None = ..., out: torch.Tensor | None = ...,
                stream: torch.cuda.Stream | None = ...) -> torch.Tensor:
        """Collective on every rank: input is what DispatchGroupGemm returned after the activation,
        [n,K_local] or [capacity_m*topk,K_local]; routing and expert_weight are this rank's [rows,topk].
        Returns this rank's [rows,N].
        """

    def __call__(self, input: torch.Tensor, weight: torch.Tensor, routing: torch.Tensor,
                 expert_weight: torch.Tensor, *, input_layout: TensorLayout | None = ...,
                 output_layout: TensorLayout | None = ..., out: torch.Tensor | None = ...,
                 stream: torch.cuda.Stream | None = ...) -> torch.Tensor:
        """Collective on every rank: input is what DispatchGroupGemm returned after the activation,
        [n,K_local] or [capacity_m*topk,K_local]; routing and expert_weight are this rank's [rows,topk].
        Returns this rank's [rows,N].
        """
