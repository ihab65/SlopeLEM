"""Frozen result containers returned by the engine."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class AnalysisResult:
    """Factor of safety for an explicit batch of trial circles.

    ``fs`` has shape ``(N, K)``; ``xc``/``yc``/``r`` have shape ``(B, K)`` with
    ``B == 1`` for shared circles and ``B == N`` for per-sample circles.
    """

    fs: np.ndarray
    xc: np.ndarray
    yc: np.ndarray
    r: np.ndarray
    flags: np.ndarray
    method: str

    @property
    def valid_mask(self) -> np.ndarray:
        return np.isfinite(self.fs)


@dataclass(frozen=True)
class SearchConfig:
    """Configuration for the multi-level adaptive pattern search."""

    xc_range: tuple[float, float]
    yc_range: tuple[float, float]
    r_range: tuple[float, float]
    levels: int = 8
    grid: tuple[int, int, int] = (5, 5, 5)
    shrink: float = 0.5
    memory_budget: int = 256 * 1024**2
    max_iter: int = 50
    tol: float = 1e-5
    m_min: float = 0.2
    n_slices: int | None = None


@dataclass(frozen=True)
class SearchResult:
    """Critical slip surface result.

    In ``shared`` mode the arrays have length ``N`` (the shared circle is
    repeated for every sample).  In ``per_sample`` mode they have length
    ``n_sub`` (the number of subsidied samples searched individually).
    """

    fs: np.ndarray
    xc: np.ndarray
    yc: np.ndarray
    r: np.ndarray
    flags: np.ndarray
    method: str
    mode: str
    n_evaluations: int
    levels: int
