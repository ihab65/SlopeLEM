"""Memory-bounded chunk planning for the tensor kernel."""

from __future__ import annotations

# Conservative counts of simultaneously live (N, K, M) and (B, K, M, L) arrays.
_C_KM = 6
_C_KLM = 2


def plan_k_chunk(N: int, K: int, M: int, L: int, B: int, budget: int) -> int:
    """Number of trial circles that fit in ``budget`` bytes."""
    per_k = 8.0 * M * (_C_KM * N + _C_KLM * B * L)
    if per_k <= 0:
        return int(K)
    size = int(budget // per_k)
    return int(min(K, max(1, size)))


def plan_n_chunk(N: int, Kc: int, M: int, budget: int) -> int:
    """Number of samples that fit in ``budget`` bytes for a fixed K-chunk."""
    per_n = 8.0 * Kc * M * _C_KM
    if per_n <= 0:
        return int(N)
    size = int(budget // per_n)
    return int(min(N, max(1, size)))
