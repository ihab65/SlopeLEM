"""Vectorized Simplified Bishop kernel."""

from __future__ import annotations

import numpy as np

from ..flags import Flags
from ..geometry import Geometry
from ..hydraulics import WaterTable
from ..params import ParamSpace
from .base import prepare_terms, unbatch


class BishopMethod:
    """Simplified Bishop method (circular surfaces, horizontal interslice)."""

    name = "bishop"

    def factor_of_safety(
        self,
        geom: Geometry,
        params: ParamSpace,
        water: WaterTable | None,
        gamma_w: float,
        *,
        max_iter: int = 50,
        tol: float = 1e-5,
        m_min: float = 0.2,
    ) -> tuple[np.ndarray, np.ndarray]:
        terms = prepare_terms(geom, params, water, gamma_w)
        N = params.n
        B, K = geom.b.shape
        M = geom.n_slices

        sin_a = unbatch(terms.sin_a, B)
        b = unbatch(terms.b, B)
        driving = np.sum(terms.W * sin_a, axis=-1)  # (N, K)
        T = terms.c * b[..., None] + np.clip(
            terms.W - terms.ub, 0.0, None
        ) * terms.tan_phi

        if B == 1:
            flags = np.broadcast_to(geom.circle_flags, (N, K)).astype(np.int64).copy()
        else:
            flags = geom.circle_flags.astype(np.int64).copy()
        geom_ok = flags == Flags.OK

        nonpos = geom_ok & (~np.isfinite(driving) | (driving <= 0.0))
        flags[nonpos] |= int(Flags.NONPOSITIVE_DRIVING)
        active = geom_ok & ~nonpos

        NM = N * K
        Tf = T.reshape(NM, M)
        tanf = terms.tan_phi.reshape(NM, M)
        df = driving.reshape(NM)
        fsf = np.ones(NM)
        nanf = np.zeros(NM, dtype=bool)
        nonconv = np.zeros(NM, dtype=bool)
        flags_flat = flags.reshape(NM)

        if B == 1:
            sin_g, cos_g = terms.sin_a[0], terms.cos_a[0]
            sin_flat = cos_flat = None
        else:
            sin_g = cos_g = None
            sin_flat = terms.sin_a.reshape(NM, M)
            cos_flat = terms.cos_a.reshape(NM, M)

        act = active.reshape(NM).copy()
        idx = np.flatnonzero(act)

        for _ in range(max_iter):
            if idx.size == 0:
                break
            if B == 1:
                kk = idx % K
                sa, ca = sin_g[kk], cos_g[kk]
            else:
                sa, ca = sin_flat[idx], cos_flat[idx]
            old = fsf[idx]
            ma = ca + sa * tanf[idx] / old[:, None]
            with np.errstate(divide="ignore", invalid="ignore"):
                fs_new = (Tf[idx] / ma).sum(axis=1) / df[idx]
            bad = ~np.isfinite(fs_new) | np.any(ma <= 0.0, axis=1)
            converged = (~bad) & (np.abs(fs_new - old) < tol)
            fsf[idx] = np.where(bad, old, fs_new)
            nanf[idx[bad]] = True
            idx = idx[~(bad | converged)]

        nonconv[idx] = True
        flags_flat[nanf] |= int(Flags.NAN)
        flags_flat[nonconv] |= int(Flags.NONCONVERGED)

        done = act & ~nanf & ~nonconv
        pos = np.flatnonzero(done)
        if pos.size:
            if B == 1:
                kk = pos % K
                sa, ca = sin_g[kk], cos_g[kk]
            else:
                sa, ca = sin_flat[pos], cos_flat[pos]
            ma = ca + sa * tanf[pos] / fsf[pos][:, None]
            m_min_vals = np.min(ma, axis=1)
            low = pos[m_min_vals < m_min]
            flags_flat[low] |= int(Flags.LOW_M_ALPHA)
            done[low] = False

        fs = np.where(done, fsf, np.inf).reshape(N, K)
        return fs, flags_flat.reshape(N, K)
