"""Ordinary method of slices (Fellenius / Swedish circle method)."""

from __future__ import annotations

import numpy as np

from ..flags import Flags
from ..geometry import Geometry
from ..hydraulics import WaterTable
from ..params import ParamSpace
from .base import prepare_terms, unbatch


class FelleniusMethod:
    """Ordinary (Fellenius) method; linear in the factor of safety."""

    name = "fellenius"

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

        sin_a = unbatch(terms.sin_a, B)
        cos_a = unbatch(terms.cos_a, B)
        b = unbatch(terms.b, B)
        safe_cos = np.maximum(cos_a, 1e-12)

        driving = np.sum(terms.W * sin_a, axis=-1)  # (N, K)
        base_len = b[..., None] / safe_cos
        ub_l = terms.ub / safe_cos
        resistance = terms.c * base_len + np.clip(
            terms.W * cos_a - ub_l, 0.0, None
        ) * terms.tan_phi
        numerator = np.sum(resistance, axis=-1)

        if B == 1:
            flags = np.broadcast_to(geom.circle_flags, (N, K)).astype(np.int64).copy()
        else:
            flags = geom.circle_flags.astype(np.int64).copy()
        geom_ok = flags == Flags.OK
        nonpos = geom_ok & (~np.isfinite(driving) | (driving <= 0.0))
        flags[nonpos] |= int(Flags.NONPOSITIVE_DRIVING)

        with np.errstate(divide="ignore", invalid="ignore"):
            fs = numerator / driving
        bad = ~np.isfinite(fs) | (driving <= 0.0)
        flags[bad & geom_ok] |= int(Flags.NAN)
        fs = np.where(geom_ok & ~bad, fs, np.inf)
        return fs, flags
