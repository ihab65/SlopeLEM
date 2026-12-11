"""Soil parameter normalization and batching."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _broadcast_param(value, n: int, p: int) -> np.ndarray:
    """Normalize one soil parameter to a ``(n, p)`` float64 array.

    A 1D vector of length ``p`` is interpreted as one value per material
    (replicated across samples); a 1D vector of length ``n`` is interpreted as
    one value per sample shared across materials.
    """
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim == 0:
        return np.full((n, p), float(arr))
    if arr.ndim == 1:
        if arr.shape[0] == p:
            return arr.reshape(1, p).repeat(n, axis=0)
        if arr.shape[0] in (1, n):
            return arr.reshape(-1, 1).repeat(p, axis=1)
        raise ValueError(
            f"1D parameter of length {arr.shape[0]} is neither n={n} nor p={p}"
        )
    if arr.ndim == 2:
        if arr.shape == (1, p):
            return arr.repeat(n, axis=0)
        if arr.shape == (n, 1):
            return arr.repeat(p, axis=1)
        if arr.shape == (n, p):
            return arr
        raise ValueError(f"2D parameter shape {arr.shape} cannot be broadcast to ({n}, {p})")
    raise ValueError("soil parameters must be scalar, 1D or 2D")


def _resolve_shape(arrays, p: int | None):
    if p is None:
        p = 1
        for arr in arrays:
            if arr.ndim == 2:
                p = max(p, arr.shape[1])
    p = int(p)
    n = 1
    for arr in arrays:
        if arr.ndim == 2:
            n = max(n, arr.shape[0])
        elif arr.ndim == 1:
            if arr.shape[0] == p:
                continue
            n = max(n, arr.shape[0])
        elif arr.ndim > 2:
            raise ValueError("soil parameters must be scalar, 1D or 2D")
    return n, p


@dataclass(frozen=True)
class ParamSpace:
    """Canonical ``(N, P)`` soil parameter arrays.

    Attributes
    ----------
    c, tan_phi, gamma : np.ndarray
        Shape ``(N, P)``.  ``tan_phi`` is already ``tan(radians(phi))``.
    gamma_sat : np.ndarray | None
        Optional ``(N, P)`` saturated unit weight.
    """

    c: np.ndarray
    tan_phi: np.ndarray
    gamma: np.ndarray
    gamma_sat: np.ndarray | None = None

    @property
    def n(self) -> int:
        return int(self.c.shape[0])

    @property
    def p(self) -> int:
        return int(self.c.shape[1])

    def slice(self, start: int, stop: int) -> "ParamSpace":
        gs = None if self.gamma_sat is None else self.gamma_sat[start:stop]
        return ParamSpace(
            self.c[start:stop], self.tan_phi[start:stop], self.gamma[start:stop], gs
        )

    @classmethod
    def from_arrays(cls, c, phi_deg, gamma, gamma_sat=None, p: int | None = None):
        """Build a :class:`ParamSpace` from raw soil parameters.

        Accepts scalars, 1D arrays of ``N`` samples (broadcast over all
        materials) or full ``(N, P)`` arrays.  When ``p`` is supplied, a 1D
        array of length ``p`` is treated as one value per material.
        """
        arrays = [np.asarray(v, dtype=np.float64) for v in (c, phi_deg, gamma)]
        if gamma_sat is not None:
            arrays.append(np.asarray(gamma_sat, dtype=np.float64))
        n, np_ = _resolve_shape(arrays, p)
        # A 1D array of length N with N > 1 denotes N samples of a single
        # (shared) soil; broadcast it across every material.
        c_arr = _broadcast_param(c, n, np_)
        phi_arr = _broadcast_param(phi_deg, n, np_)
        gamma_arr = _broadcast_param(gamma, n, np_)
        tan_arr = np.tan(np.radians(phi_arr))
        gs_arr = None if gamma_sat is None else _broadcast_param(gamma_sat, n, np_)
        return cls(
            np.ascontiguousarray(c_arr, dtype=np.float64),
            np.ascontiguousarray(tan_arr, dtype=np.float64),
            np.ascontiguousarray(gamma_arr, dtype=np.float64),
            None if gs_arr is None else np.ascontiguousarray(gs_arr, dtype=np.float64),
        )

    @classmethod
    def from_dicts(cls, rows, p: int | None = None):
        """Build a :class:`ParamSpace` from ``stochops``-style dict samples.

        Each row is a mapping with keys ``"c"``, ``"phi_deg"``, ``"gamma"`` and
        optionally ``"gamma_sat"``.  Values may be scalars (single material) or
        per-material sequences of length ``P``.
        """
        rows = list(rows)
        if not rows:
            raise ValueError("ParamSpace.from_dicts requires at least one sample")
        cols: dict[str, list] = {"c": [], "phi_deg": [], "gamma": [], "gamma_sat": []}
        has_sat = False
        for row in rows:
            for key in ("c", "phi_deg", "gamma"):
                if key not in row:
                    raise KeyError(f"sample missing required key {key!r}")
                cols[key].append(row[key])
            sat = row.get("gamma_sat")
            cols["gamma_sat"].append(sat)
            has_sat = has_sat or sat is not None
        c = np.vstack([np.atleast_1d(v) for v in cols["c"]])
        phi = np.vstack([np.atleast_1d(v) for v in cols["phi_deg"]])
        gamma = np.vstack([np.atleast_1d(v) for v in cols["gamma"]])
        gs = None
        if has_sat:
            filled = [
                np.atleast_1d(0.0 if v is None else v) for v in cols["gamma_sat"]
            ]
            gs = np.vstack(filled)
        return cls.from_arrays(c, phi, gamma, gs, p=p)
