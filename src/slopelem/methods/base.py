"""Limit-equilibrium method interface and shared slice-term preparation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ..geometry import Geometry
from ..hydraulics import WaterTable, water_surface
from ..params import ParamSpace


def unbatch(x: np.ndarray, B: int) -> np.ndarray:
    """Drop the geometry batch axis when ``B == 1`` so it broadcasts over ``N``."""
    return x[0] if B == 1 else x


@dataclass
class SliceTerms:
    W: np.ndarray          # (N, K, M) total slice weight
    ub: np.ndarray         # (N, K, M) pore force u * b
    c: np.ndarray          # (N, K, M) basal cohesion
    tan_phi: np.ndarray    # (N, K, M) basal tan(phi')
    sin_a: np.ndarray      # (B, K, M)
    cos_a: np.ndarray      # (B, K, M)
    b: np.ndarray          # (B, K)


class LEMethod(Protocol):
    """Protocol implemented by every limit-equilibrium method."""

    name: str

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
        """Return ``(fs, flags)``, each of shape ``(N, K)``."""
        ...


def prepare_terms(
    geom: Geometry,
    params: ParamSpace,
    water: WaterTable | None,
    gamma_w: float,
) -> SliceTerms:
    """Compute slice weights and basal material terms with late parameter fusion."""
    N = params.n
    B, K = geom.b.shape
    M = geom.n_slices
    L = len(geom.layer_mat)
    h = geom.h
    gamma_l = params.gamma[:, geom.layer_mat]  # (N, L)

    if params.gamma_sat is None:
        if B == 1:
            W = geom.b[0][None, :, None] * np.einsum("nl,kml->nkm", gamma_l, h[0])
        else:
            W = geom.b[:, :, None] * np.einsum("nl,nkml->nkm", gamma_l, h)
    else:
        gs_l = params.gamma_sat[:, geom.layer_mat]  # (N, L)
        W = np.zeros((N, K, M))
        y_w = None if water is None else water_surface(geom, water)
        for l in range(L):
            top = unbatch(geom.bounds[..., l], B)
            bot = unbatch(geom.bounds[..., l + 1], B)
            h_l = unbatch(h[..., l], B)
            dry_term = gamma_l[:, l][:, None, None] * h_l
            if y_w is None:
                W += dry_term
            else:
                y_g = unbatch(geom.y_ground, B)
                y_b = unbatch(geom.y_base, B)
                h_sat = np.clip(
                    np.minimum(np.minimum(y_g, top), y_w) - np.maximum(y_b, bot),
                    0.0,
                    None,
                )
                W += gamma_l[:, l][:, None, None] * (h_l - h_sat) + gs_l[:, l][
                    :, None, None
                ] * h_sat
        W *= unbatch(geom.b, B)[..., None]

    mat = geom.mat_idx
    if B == 1:
        c_slice = params.c[:, mat[0]]
        tan_slice = params.tan_phi[:, mat[0]]
    else:
        idx = mat[..., None]
        c_slice = np.take_along_axis(params.c[:, None, None, :], idx, axis=3)[..., 0]
        tan_slice = np.take_along_axis(
            params.tan_phi[:, None, None, :], idx, axis=3
        )[..., 0]

    if water is None:
        ub = np.zeros((N, K, M))
    else:
        y_w = water_surface(geom, water)
        y_g = unbatch(geom.y_ground, B)
        y_b = unbatch(geom.y_base, B)
        h_w = np.clip(y_w, y_b, y_g) - y_b
        ub = gamma_w * h_w * unbatch(geom.b, B)[..., None]

    return SliceTerms(
        W=W,
        ub=ub,
        c=c_slice,
        tan_phi=tan_slice,
        sin_a=geom.sin_a,
        cos_a=geom.cos_a,
        b=geom.b,
    )
