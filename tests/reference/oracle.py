"""Independent scalar reference implementation used only by the test-suite.

This deliberately does *not* use the package's vectorized kernel and does *not*
use the compact horizontal-``b`` Bishop formula.  Instead it works slice by
slice from vertical force equilibrium and solves the moment-equilibrium factor
of safety with a bisection root finder (Fredlund & Krahn 1977, eqs. 24 and 5).
"""

from __future__ import annotations

import numpy as np


def _intersections(gx, gy, xc, yc, r):
    xs = []
    for i in range(len(gx) - 1):
        x1, y1 = gx[i], gy[i]
        x2, y2 = gx[i + 1], gy[i + 1]
        dx, dy = x2 - x1, y2 - y1
        fx, fy = x1 - xc, y1 - yc
        a = dx * dx + dy * dy
        if a <= 0.0:
            continue
        bq = 2.0 * (fx * dx + fy * dy)
        cq = fx * fx + fy * fy - r * r
        disc = bq * bq - 4.0 * a * cq
        if disc < 0.0:
            continue
        sq = np.sqrt(disc)
        for sign in (-1.0, 1.0):
            t = (-bq + sign * sq) / (2.0 * a)
            if 0.0 <= t <= 1.0:
                xs.append(x1 + t * dx)
    xs = sorted(xs)
    if len(xs) < 2:
        return None
    return xs[0], xs[-1]


def oracle_fs(
    ground_x,
    ground_y,
    boundaries,
    layer_mat,
    c,
    phi_deg,
    gamma,
    xc,
    yc,
    r,
    n_slices=200,
    slope_sign=1,
    gamma_sat=None,
    water=None,
    gamma_w=9.81,
    method="bishop",
    bottom=None,
):
    """Return the factor of safety for one circle (``nan`` if invalid)."""
    ground_x = np.asarray(ground_x, float)
    ground_y = np.asarray(ground_y, float)
    layer_mat = np.asarray(layer_mat, int)
    c = np.asarray(c, float)
    tan_phi = np.tan(np.radians(np.asarray(phi_deg, float)))
    gamma = np.asarray(gamma, float)
    L = len(layer_mat)

    inter = _intersections(ground_x, ground_y, xc, yc, r)
    if inter is None:
        return np.nan
    x_in, x_out = inter
    if x_out <= x_in:
        return np.nan
    b = (x_out - x_in) / n_slices
    xm = x_in + b * (np.arange(n_slices) + 0.5)
    y_base = yc - np.sqrt(np.maximum(0.0, r * r - (xm - xc) ** 2))
    y_ground = np.interp(xm, ground_x, ground_y)
    if np.any(y_base > y_ground + 1e-9):
        return np.nan
    if bottom is not None and np.any(y_base < bottom - 1e-9):
        return np.nan
    sin_a = slope_sign * (xc - xm) / r
    cos_a = np.sqrt(np.maximum(0.0, 1.0 - sin_a**2))

    bounds = np.empty((n_slices, L + 1))
    for l, (bx, by) in enumerate(boundaries):
        bounds[:, l] = np.interp(xm, bx, by)
    bounds[:, 0] = y_ground
    h = np.zeros((n_slices, L))
    for l in range(L):
        h[:, l] = np.maximum(
            0.0, np.minimum(y_ground, bounds[:, l]) - np.maximum(y_base, bounds[:, l + 1])
        )

    mat_idx = np.sum(bounds[:, 1:] > y_base[:, None], axis=1) if L else np.zeros(n_slices, int)
    mat_idx = np.clip(mat_idx, 0, max(L - 1, 0)).astype(int)

    if water is None:
        y_w = None
    else:
        low_x, low_y, high_x, high_y, w = water
        y_w = (1.0 - w) * np.interp(xm, low_x, low_y) + w * np.interp(
            xm, high_x, high_y
        )

    W = np.zeros(n_slices)
    for l in range(L):
        if gamma_sat is None or y_w is None:
            W += gamma[layer_mat[l]] * h[:, l]
        else:
            h_sat = np.maximum(
                0.0,
                np.minimum(np.minimum(y_ground, bounds[:, l]), y_w)
                - np.maximum(y_base, bounds[:, l + 1]),
            )
            W += gamma[layer_mat[l]] * (h[:, l] - h_sat) + gamma_sat[
                layer_mat[l]
            ] * h_sat
    W *= b

    if y_w is None:
        ub = np.zeros(n_slices)
    else:
        h_w = np.clip(y_w, y_base, y_ground) - y_base
        ub = gamma_w * h_w * b

    c_s = c[mat_idx]
    tp_s = tan_phi[mat_idx]
    l_base = b / cos_a
    driving = np.sum(W * sin_a)
    if not np.isfinite(driving) or driving <= 0.0:
        return np.nan

    if method == "fellenius":
        resist = c_s * l_base + np.maximum(W * cos_a - ub / cos_a, 0.0) * tp_s
        return float(np.sum(resist) / driving)

    # Simplified Bishop: vertical force equilibrium + moment equilibrium,
    # solved by bisection on the factor of safety.
    def g(F):
        m_alpha = cos_a + sin_a * tp_s / F
        P = (W - c_s * l_base * sin_a / F + ub / cos_a * tp_s * sin_a / F) / m_alpha
        resist = c_s * l_base + (P - ub / cos_a) * tp_s
        return np.sum(resist) / driving - F

    lo, hi = 1e-4, 1e3
    g_lo, g_hi = g(lo), g(hi)
    if not (np.isfinite(g_lo) and np.isfinite(g_hi)) or g_lo < 0.0 or g_hi > 0.0:
        return np.nan
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if g(mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)
