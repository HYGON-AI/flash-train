from collections.abc import Callable, Sequence


class _MoeSession:
    """One persistent MoE operator: AGGroupGemm when is_ag is true, MoEReduceRS otherwise."""

    def __init__(self, is_ag: bool, rank: int, world_size: int, device: int, allgather: Callable[[bytes], bytes], *,
                 m_dim: int, n_dim: int, k_dim: int, num_experts: int, topk: int, capacity_m: int, route: str,
                 rank_m_sizes: Sequence[int], n_chunks: int, stream: int) -> None:
        """Collective on every rank; allgather receives bytes and returns world_size times as many, rank-ordered."""

    def execute(self, tensors: Sequence[tuple[int, Sequence[int], int, int, int]], stream: int) -> None:
        """Runs input, weight, routing, [expert_weight], output, each as (data_ptr, shape, dtype code, identity,
        version); dtype codes are 0 bf16, 1 int32, 2 int64."""

    def set_rank_m_sizes(self, m_dim: int, rank_m_sizes: Sequence[int]) -> None:
        """Collective update of M; the capacity and route of the session stay unchanged."""

    def synchronize(self) -> None:
        """Waits for the most recent successful execution of this session."""

    def close(self) -> None:
        """Waits for local completion and releases the session; repeated calls do nothing."""
