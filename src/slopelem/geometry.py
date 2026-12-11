"""Geometric kernel: circle-ground intersection, slicing and layer tiling.

All arrays follow the axis convention used throughout the package::

    axis 0 -> B  (1 for shared circles, N for per-sample circles)
    axis 1 -> K  (trial circles)
    axis 2 -> M  (vertical slices)
    axis 3 -> L  (stratigraphic layers, geometry only)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .flags import Flags

_EPS = 1e-9


@dataclass
class Geometry:
    xc: np.ndarray          # (B, K)
    yc: np.ndarray          # (B, K)
    r: np.ndarray           # (B, K)
    b: np.ndarray           # (B, K) slice width
    xm: np.ndarray          # (B, K, M) slice midpoints
    y_base: np.ndarray      # (B, K, M)
    y_ground: np.ndarray    # (B, K, M)
    sin_a: np.ndarray       # (B, K, M)
    cos_a: np.ndarray       # (B, K, M)
    h: np.ndarray           # (B, K, M, L) layer thickness
    bounds: np.ndarray      # (B, K, M, L+1) boundary elevations
    mat_idx: np.ndarray     # (B, K, M) int material index of the base
    layer_mat: np.ndarray   # (L,) int maps layer -> material id
    circle_flags: np.ndarray  # (B, K) int
    x_in: np.ndarray        # (B, K)
    x_out: np.ndarray       # (B, K)

    @property
    def valid(self) -> np.ndarray:
        return self.circle_flags == Flags.OK

    @property
    def b_shape(self) -> tuple[int, int, int, int]:
        return (self.b.shape[0], self.b.shape[1], self.xm.shape[2], self.h.shape[3])

    @property
    def n_slices(self) -> int:
        return int(self.xm.shape[2])


def _circle_ground_intersections(ground_x, ground_y, xc, yc, r):
    """Return outer intersection abscissae ``x_in``/``x_out`` for each circle."""
    b_shape = xc.shape
    x_in = np.full(b_shape, np.inf)
    x_out = np.full(b_shape, -np.inf)
    count = np.zeros(b_shape, dtype=np.int64)
    for i in range(len(ground_x) - 1):
        x1, y1 = ground_x[i], ground_y[i]
        x2, y2 = ground_x[i + 1], ground_y[i + 1]
        dx, dy = x2 - x1, y2 - y1
        fx, fy = x1 - xc, y1 - yc
        a = dx * dx + dy * dy
        if a <= 0.0:
            continue
        bq = 2.0 * (fx * dx + fy * dy)
        cq = fx * fx + fy * fy - r * r
        disc = bq * bq - 4.0 * a * cq
        ok = disc >= 0.0
        sq = np.sqrt(np.where(ok, disc, 0.0))
        for sign in (-1.0, 1.0):
            t = (-bq + sign * sq) / (2.0 * a)
            good = ok & (t >= 0.0) & (t <= 1.0)
            x = x1 + t * dx
            x_in = np.where(good, np.minimum(x_in, x), x_in)
            x_out = np.where(good, np.maximum(x_out, x), x_out)
            count += good.astype(np.int64)
    return x_in, x_out, count


def build_geometry(
    ground_x: np.ndarray,
    ground_y: np.ndarray,
    boundaries: list[tuple[np.ndarray, np.ndarray]],
    layer_mat: np.ndarray,
    xc: np.ndarray,
    yc: np.ndarray,
    r: np.ndarray,
    n_slices: int,
    slope_sign: int,
) -> Geometry:
    """Build the full ``(B, K, M[, L])`` geometry for a batch of circles.

    ``boundaries[0]`` must be the ground surface; ``boundaries[l]`` is the top
    of layer ``l`` and the bottom boundary of layer ``l - 1``.  All boundaries
    are evaluated on the same slice midpoints, guaranteeing that the layer
    thicknesses tile the slice exactly.
    """
    ground_x = np.asarray(ground_x, dtype=np.float64)
    ground_y = np.asarray(ground_y, dtype=np.float64)
    xc = np.asarray(xc, dtype=np.float64)
    yc = np.asarray(yc, dtype=np.float64)
    r = np.asarray(r, dtype=np.float64)
    layer_mat = np.asarray(layer_mat, dtype=np.intp)
    B, K = xc.shape
    M = int(n_slices)
    L = len(boundaries) - 1
    flags = np.zeros((B, K), dtype=np.int64)

    x_in, x_out, count = _circle_ground_intersections(ground_x, ground_y, xc, yc, r)
    circle_ok = (count >= 2) & (x_out > x_in) & np.isfinite(x_in) & np.isfinite(x_out)
    flags[~circle_ok] |= int(Flags.INVALID_INTERSECTION)

    x_in_s = np.where(circle_ok, x_in, 0.0)
    x_out_s = np.where(circle_ok, x_out, 1.0)
    b = (x_out_s - x_in_s) / M
    b = np.where(circle_ok, b, 1.0)
    m_ar = np.arange(M, dtype=np.float64)
    xm = x_in_s[..., None] + b[..., None] * (m_ar + 0.5)

    off = xm - xc[..., None]
    y_base = yc[..., None] - np.sqrt(np.maximum(0.0, r[..., None] ** 2 - off**2))
    sin_a = slope_sign * (xc[..., None] - xm) / r[..., None]
    sin_a = np.clip(sin_a, -1.0, 1.0)
    cos_a = np.sqrt(np.maximum(0.0, 1.0 - sin_a**2))

    y_ground = np.interp(xm, ground_x, ground_y)

    gx0, gx1 = ground_x[0], ground_x[-1]
    out_of_domain = np.any((xm < gx0 - _EPS) | (xm > gx1 + _EPS), axis=-1)
    flags |= np.where(out_of_domain, int(Flags.OUT_OF_DOMAIN), 0)
    base_above = np.any(y_base > y_ground + _EPS, axis=-1)
    flags |= np.where(base_above, int(Flags.BASE_ABOVE_GROUND), 0)

    bounds = np.empty((B, K, M, L + 1), dtype=np.float64)
    for l, (bx, by) in enumerate(boundaries):
        bounds[..., l] = np.interp(xm, bx, by)
    bounds[..., 0] = y_ground

    h = np.empty((B, K, M, L), dtype=np.float64)
    for l in range(L):
        top = bounds[..., l]
        bot = bounds[..., l + 1]
        h[..., l] = np.clip(
            np.minimum(y_ground, top) - np.maximum(y_base, bot), 0.0, None
        )

    span = y_ground - y_base
    gap = np.abs(h.sum(axis=-1) - span)
    watertight_bad = np.any((gap > _EPS) & circle_ok[..., None], axis=-1)
    flags |= np.where(watertight_bad, int(Flags.WATERTIGHT_VIOLATION), 0)

    if L > 0:
        below_bottom = np.any(y_base < bounds[..., L] - _EPS, axis=-1)
    else:
        below_bottom = np.zeros((B, K), dtype=bool)
    no_material = below_bottom & circle_ok
    flags |= np.where(no_material, int(Flags.NO_BASAL_MATERIAL), 0)
    flags |= np.where(no_material, int(Flags.OUT_OF_DOMAIN), 0)

    if L > 0:
        mat_idx = np.sum(bounds[..., 1:] > y_base[..., None], axis=-1)
        mat_idx = np.clip(mat_idx, 0, L - 1).astype(np.intp)
    else:
        mat_idx = np.zeros((B, K, M), dtype=np.intp)

    return Geometry(
        xc=xc,
        yc=yc,
        r=r,
        b=b,
        xm=xm,
        y_base=y_base,
        y_ground=y_ground,
        sin_a=sin_a,
        cos_a=cos_a,
        h=h,
        bounds=bounds,
        mat_idx=mat_idx,
        layer_mat=layer_mat,
        circle_flags=flags,
        x_in=x_in,
        x_out=x_out,
    )
