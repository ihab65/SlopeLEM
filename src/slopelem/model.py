"""Fluent builder and the normalized, stateless slope model."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from ._chunk import plan_k_chunk, plan_n_chunk
from .geometry import build_geometry
from .hydraulics import WaterTable
from .methods import LEMethod, get_method
from .params import ParamSpace
from .results import AnalysisResult, SearchConfig, SearchResult
from .search import nested_search

_TOL = 1e-9
_MEMORY_DEFAULT = 256 * 1024**2


def _dir_to_sign(direction) -> int:
    if isinstance(direction, (int, np.integer)) and not isinstance(direction, bool):
        if int(direction) == 1:
            return 1
        if int(direction) == -1:
            return -1
        raise ValueError("numeric slide_direction must be +1 or -1")
    key = str(direction).strip().lower()
    if key in {"with_x", "+x", "right", "positive"}:
        return 1
    if key in {"against_x", "-x", "left", "negative"}:
        return -1
    raise ValueError(
        "slide_direction must be 'with_x'/'against_x' or +1/-1, "
        f"got {direction!r}"
    )


def _norm_boundary(bottom, gx0: float, gx1: float):
    if np.isscalar(bottom) and not isinstance(bottom, (str, bytes)):
        value = float(bottom)
        return np.array([gx0, gx1]), np.array([value, value])
    if isinstance(bottom, tuple) and len(bottom) == 2:
        x = np.asarray(bottom[0], dtype=np.float64)
        y = np.asarray(bottom[1], dtype=np.float64)
        if x.ndim == 0:
            return np.array([gx0, gx1]), np.array([float(y), float(y)])
        if x.shape != y.shape:
            raise ValueError("layer boundary x and y must have the same shape")
        if x.ndim != 1 or x.size < 2:
            raise ValueError("layer boundary polyline needs at least two points")
        if np.any(np.diff(x) <= 0.0):
            raise ValueError("layer boundary x must be strictly increasing")
        return x, y
    raise TypeError(
        "layer bottom must be a scalar elevation or a (x, y) tuple of arrays"
    )


def _coerce_circles(circles):
    """Normalize user circles to ``(xc, yc, r)`` arrays with a batch axis."""
    if isinstance(circles, tuple) and len(circles) == 3:
        xc, yc, r = (np.asarray(c, dtype=np.float64) for c in circles)
    else:
        arr = np.asarray(circles, dtype=np.float64)
        if arr.ndim == 1 and arr.shape[0] == 3:
            xc, yc, r = (arr[i : i + 1] for i in range(3))
        elif arr.ndim == 2 and arr.shape[1] == 3:
            xc, yc, r = (arr[:, i] for i in range(3))
        elif arr.ndim == 3 and arr.shape[2] == 3:
            xc, yc, r = (arr[..., i] for i in range(3))
        else:
            raise ValueError(
                "circles must be (xc, yc, r) arrays, (K, 3) or (N, K, 3)"
            )
    if xc.ndim == 0:
        xc, yc, r = xc.reshape(1, 1), yc.reshape(1, 1), r.reshape(1, 1)
    elif xc.ndim == 1:
        xc, yc, r = xc[None, :], yc[None, :], r[None, :]
    elif xc.ndim != 2:
        raise ValueError("circle arrays must be 1D or 2D")
    if not (xc.shape == yc.shape == r.shape):
        raise ValueError("xc, yc and r must share the same shape")
    return xc, yc, r


@dataclass(frozen=True)
class BuiltSlope:
    """Validated slope ready for deterministic or probabilistic evaluation."""

    ground_x: np.ndarray
    ground_y: np.ndarray
    boundaries: tuple
    layer_mat: np.ndarray
    params: ParamSpace
    water: WaterTable | None
    slope_sign: int
    gamma_w: float
    n_slices: int

    def _geom(self, xc, yc, r):
        return build_geometry(
            self.ground_x,
            self.ground_y,
            list(self.boundaries),
            self.layer_mat,
            xc,
            yc,
            r,
            self.n_slices,
            self.slope_sign,
        )

    def evaluate(
        self,
        circles,
        method: str | LEMethod = "bishop",
        *,
        memory_budget: int = _MEMORY_DEFAULT,
        max_iter: int = 50,
        tol: float = 1e-5,
        m_min: float = 0.2,
    ) -> AnalysisResult:
        """Evaluate a batch of trial circles, chunked to respect ``memory_budget``."""
        method_obj = get_method(method)
        xc, yc, r = _coerce_circles(circles)
        B, K = xc.shape
        N = self.params.n
        if B not in (1, N):
            raise ValueError(
                f"per-sample circle batch has B={B} but there are N={N} samples"
            )
        L = len(self.boundaries) - 1
        fs = np.full((N, K), np.inf)
        flags = np.zeros((N, K), dtype=np.int64)

        k_step = plan_k_chunk(N, K, self.n_slices, L, B, memory_budget)
        for k0 in range(0, K, k_step):
            k1 = min(K, k0 + k_step)
            geom = self._geom(xc[..., k0:k1], yc[..., k0:k1], r[..., k0:k1])
            if B == 1:
                n_step = plan_n_chunk(N, k1 - k0, self.n_slices, memory_budget)
                for n0 in range(0, N, n_step):
                    n1 = min(N, n0 + n_step)
                    p = self.params.slice(n0, n1)
                    w = None if self.water is None else self.water.slice(n0, n1)
                    f, fl = method_obj.factor_of_safety(
                        geom, p, w, self.gamma_w,
                        max_iter=max_iter, tol=tol, m_min=m_min,
                    )
                    fs[n0:n1, k0:k1] = f
                    flags[n0:n1, k0:k1] = fl
            else:
                f, fl = method_obj.factor_of_safety(
                    geom, self.params, self.water, self.gamma_w,
                    max_iter=max_iter, tol=tol, m_min=m_min,
                )
                fs[:, k0:k1] = f
                flags[:, k0:k1] = fl

        return AnalysisResult(
            fs=fs, xc=xc, yc=yc, r=r, flags=flags, method=method_obj.name
        )

    def search(
        self,
        config: SearchConfig,
        method: str | LEMethod = "bishop",
        *,
        mode: str = "shared",
        max_samples: int = 50,
    ) -> SearchResult:
        """Locate the critical circle (shared pilot or per-sample reference)."""
        return nested_search(
            self, config, get_method(method), mode=mode, max_samples=max_samples
        )


class SlopeModel:
    """Fluent builder for a :class:`BuiltSlope`."""

    def __init__(self):
        self._ground = None
        self._bottoms: list = []
        self._mats: list[int] = []
        self._params: ParamSpace | None = None
        self._soil_raw = None
        self._water_raw = None
        self._direction = None
        self._gamma_w = 9.81
        self._n_slices = 100

    def ground(self, x, y=None):
        if y is None:
            arr = np.asarray(x, dtype=np.float64)
            x, y = arr[:, 0], arr[:, 1]
        self._ground = (np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64))
        return self

    def add_layer(self, bottom, material: int = 0):
        self._bottoms.append(bottom)
        self._mats.append(int(material))
        return self

    def soils(self, c=None, phi_deg=None, gamma=None, gamma_sat=None, *, params=None):
        if params is not None:
            self._params = params
        else:
            self._soil_raw = (c, phi_deg, gamma, gamma_sat)
        return self

    def water_table(self, low, high=None, w=None):
        self._water_raw = (low, high, w)
        return self

    def slide_direction(self, direction):
        self._direction = direction
        return self

    def slices(self, n: int):
        self._n_slices = int(n)
        return self

    def gamma_w(self, value: float):
        self._gamma_w = float(value)
        return self

    def build(self) -> BuiltSlope:
        if self._ground is None:
            raise ValueError("ground surface is required")
        gx, gy = self._ground
        if gx.ndim != 1 or gy.ndim != 1 or gx.size != gy.size or gx.size < 2:
            raise ValueError("ground x and y must be 1D arrays of equal length >= 2")
        if np.any(np.diff(gx) <= 0.0):
            raise ValueError("ground x must be strictly increasing")
        if not self._bottoms:
            raise ValueError("at least one layer is required via add_layer")

        diff = np.diff(gy)
        descending = bool(np.all(diff <= _TOL))
        ascending = bool(np.all(diff >= -_TOL))
        if not (descending or ascending):
            raise ValueError("ground surface must be monotone (single-sided slope)")

        if self._direction is None:
            slope_sign = 1 if descending else -1
        else:
            slope_sign = _dir_to_sign(self._direction)
            if descending and not ascending and slope_sign == -1:
                warnings.warn(
                    "slide_direction is inconsistent with a ground surface that "
                    "descends toward +x; using the supplied direction anyway.",
                    UserWarning,
                    stacklevel=2,
                )
            if ascending and not descending and slope_sign == 1:
                warnings.warn(
                    "slide_direction is inconsistent with a ground surface that "
                    "descends toward -x; using the supplied direction anyway.",
                    UserWarning,
                    stacklevel=2,
                )

        gx0, gx1 = float(gx[0]), float(gx[-1])
        boundaries = [(gx, gy)] + [
            _norm_boundary(b, gx0, gx1) for b in self._bottoms
        ]
        layer_mat = np.asarray(self._mats, dtype=np.intp)
        n_layers = len(layer_mat)
        n_materials = int(layer_mat.max()) + 1

        probe_x = gx
        for l in range(n_layers):
            top = np.interp(probe_x, *boundaries[l])
            bot = np.interp(probe_x, *boundaries[l + 1])
            if np.any(bot > top + _TOL):
                raise ValueError(f"layer {l} bottom is above its top boundary")

        if self._params is not None:
            params = self._params
        elif self._soil_raw is not None:
            c, phi, gamma, gamma_sat = self._soil_raw
            params = ParamSpace.from_arrays(c, phi, gamma, gamma_sat, p=n_materials)
        else:
            raise ValueError("soil parameters are required via soils(...)")

        water = self._build_water(params, gx0, gx1)
        if water is not None and water.w.shape[0] != params.n:
            if water.w.size == 1:
                water = WaterTable(
                    water.low_x, water.low_y, water.high_x, water.high_y,
                    np.full(params.n, float(water.w.ravel()[0])),
                )
            else:
                raise ValueError(
                    "water-table weight w must be scalar or have length equal "
                    f"to the number of samples N={params.n}"
                )

        return BuiltSlope(
            ground_x=gx,
            ground_y=gy,
            boundaries=tuple(boundaries),
            layer_mat=layer_mat,
            params=params,
            water=water,
            slope_sign=slope_sign,
            gamma_w=self._gamma_w,
            n_slices=self._n_slices,
        )

    def _build_water(self, params: ParamSpace, gx0: float, gx1: float):
        if self._water_raw is None:
            return None
        low, high, w = self._water_raw
        if low is None:
            return None
        low_poly = self._norm_water(low, gx0, gx1)
        high_poly = low_poly if high is None else self._norm_water(high, gx0, gx1)
        if w is None:
            w_arr = np.zeros(params.n)
        else:
            w_arr = np.asarray(w, dtype=np.float64).ravel()
        return WaterTable(low_poly[0], low_poly[1], high_poly[0], high_poly[1], w_arr)

    @staticmethod
    def _norm_water(table, gx0: float, gx1: float):
        if np.isscalar(table) and not isinstance(table, (str, bytes)):
            v = float(table)
            return np.array([gx0, gx1]), np.array([v, v])
        if isinstance(table, tuple) and len(table) == 2:
            x = np.asarray(table[0], dtype=np.float64)
            y = np.asarray(table[1], dtype=np.float64)
            if x.ndim == 0:
                return np.array([gx0, gx1]), np.array([float(y), float(y)])
            if x.size < 2:
                raise ValueError("water-table polyline needs at least two points")
            return x, y
        raise TypeError("water table must be a scalar elevation or (x, y) tuple")
