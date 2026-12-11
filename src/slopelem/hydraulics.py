"""Phreatic surface handling and pore-water force ``u * b``."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import Geometry


@dataclass(frozen=True)
class WaterTable:
    """Two bounding water-table polylines plus a per-sample blend weight.

    ``w`` has shape ``(N,)`` and lives in ``[0, 1]``.  A deterministic water
    table is represented by ``high == low`` and ``w == 0``.
    """

    low_x: np.ndarray
    low_y: np.ndarray
    high_x: np.ndarray
    high_y: np.ndarray
    w: np.ndarray

    def slice(self, start: int, stop: int) -> "WaterTable":
        return WaterTable(
            self.low_x, self.low_y, self.high_x, self.high_y, self.w[start:stop]
        )


def water_surface(geom: Geometry, water: WaterTable) -> np.ndarray:
    """Blended phreatic elevation evaluated at slice midpoints, ``(N, K, M)``."""
    B = geom.b.shape[0]
    y_low = np.interp(geom.xm, water.low_x, water.low_y)
    y_high = np.interp(geom.xm, water.high_x, water.high_y)
    w = np.asarray(water.w, dtype=np.float64)
    if B == 1:
        return (1.0 - w)[:, None, None] * y_low[0][None] + w[:, None, None] * y_high[0][None]
    return (1.0 - w)[:, None, None] * y_low + w[:, None, None] * y_high
