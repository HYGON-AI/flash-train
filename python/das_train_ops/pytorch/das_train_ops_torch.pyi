from collections.abc import Sequence

import torch
import torch.distributed as distributed


class _AGDispatchGroupGemm:
    """One AGDispatchGroupGemm operator, created by its first execute."""

    def __init__(self, *, process_group: distributed.ProcessGroup | None, device: torch.device | str | int | None,
                 capacity_m: int, route: str) -> None: ...

    capacity_m: int
    rank: int
    world_size: int
    device: torch.device | None
    route: str

    @property
    def closed(self) -> bool: ...

    def execute(self, input: torch.Tensor, weight: torch.Tensor, routing: torch.Tensor, *,
                rank_m_sizes: Sequence[int] | None = ..., out: torch.Tensor | None = ...,
                stream: torch.cuda.Stream | None = ..., weight_version: int | None = ...,
                routing_version: int | None = ...) -> torch.Tensor:
        """Collective on every rank: the first call creates the operator, a changed M updates it."""

    def close(self) -> None: ...

    def __enter__(self) -> _AGDispatchGroupGemm: ...

    def __exit__(self, exception_type: object, exception: object, traceback: object) -> None: ...


class _GroupGemmCombineRS:
    """One GroupGemmCombineRS operator, created by its first execute."""

    def __init__(self, *, process_group: distributed.ProcessGroup | None, device: torch.device | str | int | None,
                 capacity_m: int, route: str, n_chunks: int = ...) -> None: ...

    capacity_m: int
    rank: int
    world_size: int
    device: torch.device | None
    route: str

    @property
    def closed(self) -> bool: ...

    def execute(self, input: torch.Tensor, weight: torch.Tensor, routing: torch.Tensor,
                expert_weight: torch.Tensor, *, rank_m_sizes: Sequence[int] | None = ...,
                out: torch.Tensor | None = ..., stream: torch.cuda.Stream | None = ...,
                weight_version: int | None = ..., routing_version: int | None = ...) -> torch.Tensor:
        """Collective on every rank: the first call creates the operator, a changed M updates it."""

    def close(self) -> None: ...

    def __enter__(self) -> _GroupGemmCombineRS: ...

    def __exit__(self, exception_type: object, exception: object, traceback: object) -> None: ...
