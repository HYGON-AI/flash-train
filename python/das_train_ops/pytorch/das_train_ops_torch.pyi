from collections.abc import Sequence

import torch
import torch.distributed as distributed


class _AGDispatchGroupGemm:
    """One persistent AGDispatchGroupGemm operator."""

    def __init__(self, m_dim: int, n_dim: int, k_dim: int, num_experts: int, *, topk: int, capacity_m: int,
                 route: str, rank_m_sizes: Sequence[int] | None, process_group: distributed.ProcessGroup | None,
                 device: torch.device | str | int | None) -> None:
        """Collective on every rank."""

    m_dim: int
    n_dim: int
    k_dim: int
    num_experts: int
    topk: int
    capacity_m: int
    rank: int
    world_size: int
    rank_m_sizes: tuple[int, ...]
    device: torch.device
    route: str

    @property
    def closed(self) -> bool: ...

    def execute(self, input: torch.Tensor, weight: torch.Tensor, routing: torch.Tensor, *,
                out: torch.Tensor | None = ..., stream: torch.cuda.Stream | None = ...,
                weight_version: int | None = ..., routing_version: int | None = ...) -> torch.Tensor: ...

    def set_rank_m_sizes(self, m_dim: int, rank_m_sizes: Sequence[int] | None = ...) -> None: ...

    def synchronize(self) -> None: ...

    def close(self) -> None: ...

    def __enter__(self) -> _AGDispatchGroupGemm: ...

    def __exit__(self, exception_type: object, exception: object, traceback: object) -> None: ...


class _GroupGemmCombineRS:
    """One persistent GroupGemmCombineRS operator."""

    def __init__(self, m_dim: int, n_dim: int, k_dim: int, num_experts: int, *, topk: int, capacity_m: int,
                 route: str, rank_m_sizes: Sequence[int] | None, process_group: distributed.ProcessGroup | None,
                 device: torch.device | str | int | None, n_chunks: int = ...) -> None:
        """Collective on every rank."""

    m_dim: int
    n_dim: int
    k_dim: int
    num_experts: int
    topk: int
    capacity_m: int
    rank: int
    world_size: int
    rank_m_sizes: tuple[int, ...]
    device: torch.device
    route: str

    @property
    def closed(self) -> bool: ...

    def execute(self, input: torch.Tensor, weight: torch.Tensor, routing: torch.Tensor, expert_weight: torch.Tensor, *,
                out: torch.Tensor | None = ..., stream: torch.cuda.Stream | None = ...,
                weight_version: int | None = ..., routing_version: int | None = ...) -> torch.Tensor: ...

    def set_rank_m_sizes(self, m_dim: int, rank_m_sizes: Sequence[int] | None = ...) -> None: ...

    def synchronize(self) -> None: ...

    def close(self) -> None: ...

    def __enter__(self) -> _GroupGemmCombineRS: ...

    def __exit__(self, exception_type: object, exception: object, traceback: object) -> None: ...
