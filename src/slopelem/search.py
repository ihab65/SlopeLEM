"""Multi-level adaptive pattern search for the critical slip circle."""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from .methods import LEMethod
from .results import SearchConfig, SearchResult


def _candidates(xc_range, yc_range, r_range, grid):
    nx, ny, nr = grid
    xs = np.linspace(xc_range[0], xc_range[1], nx)
    ys = np.linspace(yc_range[0], yc_range[1], ny)
    rs = np.linspace(max(r_range[0], 1e-6), max(r_range[1], 1e-6 + 1e-9), nr)
    X, Y, R = np.meshgrid(xs, ys, rs, indexing="ij")
    return X.ravel(), Y.ravel(), R.ravel()


def _score(fs: np.ndarray) -> np.ndarray:
    finite = np.isfinite(fs)
    count = finite.sum(axis=0)
    total = np.nansum(np.where(finite, fs, np.nan), axis=0)
    return np.where(count > 0, total / np.maximum(count, 1), np.inf)


def _refine(rng, center, shrink):
    lo, hi = rng
    half = (hi - lo) * 0.5 * shrink
    lo, hi = center - half, center + half
    if lo <= 1e-6:
        lo = 1e-6
        hi = max(hi, lo + 1e-3)
    return lo, hi


def _evaluate_candidates(built, config, method, xc, yc, r):
    return built.evaluate(
        (xc, yc, r),
        method,
        memory_budget=config.memory_budget,
        max_iter=config.max_iter,
        tol=config.tol,
        m_min=config.m_min,
    )


def _run_levels(built, config: SearchConfig, method: LEMethod):
    xc_range = (float(config.xc_range[0]), float(config.xc_range[1]))
    yc_range = (float(config.yc_range[0]), float(config.yc_range[1]))
    r_range = (float(config.r_range[0]), float(config.r_range[1]))

    best_score = np.inf
    best = None
    n_eval = 0

    for _ in range(config.levels):
        X, Y, R = _candidates(xc_range, yc_range, r_range, config.grid)
        res = _evaluate_candidates(built, config, method, X, Y, R)
        n_eval += int(X.size)
        score = _score(res.fs)
        k = int(np.argmin(score))
        if not np.isfinite(score[k]):
            if best is None:
                raise ValueError(
                    "no valid trial circles were found inside the search bounds"
                )
            break
        if score[k] < best_score:
            best_score = float(score[k])
            best = (float(X[k]), float(Y[k]), float(R[k]))
        xc_range = _refine(xc_range, float(X[k]), config.shrink)
        yc_range = _refine(yc_range, float(Y[k]), config.shrink)
        r_range = _refine(r_range, float(R[k]), config.shrink)

    if best is None:
        raise ValueError("no valid trial circles were found inside the search bounds")
    return best[0], best[1], best[2], n_eval


def _subsample_indices(n: int, max_samples: int) -> np.ndarray:
    if n <= max_samples:
        return np.arange(n)
    return np.unique(np.linspace(0, n - 1, max_samples).round().astype(int))


def nested_search(
    built,
    config: SearchConfig,
    method: LEMethod,
    *,
    mode: str = "shared",
    max_samples: int = 50,
) -> SearchResult:
    mode = mode.lower()
    if mode == "shared":
        xc, yc, r, n_eval = _run_levels(built, config, method)
        res = _evaluate_candidates(
            built, config, method,
            np.array([xc]), np.array([yc]), np.array([r]),
        )
        fs = res.fs[:, 0]
        flags = res.flags[:, 0]
        n = int(fs.shape[0])
        return SearchResult(
            fs=fs,
            xc=np.full(n, xc),
            yc=np.full(n, yc),
            r=np.full(n, r),
            flags=flags,
            method=method.name,
            mode="shared",
            n_evaluations=n_eval,
            levels=config.levels,
        )

    if mode == "per_sample":
        n_total = built.params.n
        sel = _subsample_indices(n_total, max_samples)
        fss, xcs, ycs, rrs, fls = [], [], [], [], []
        total = 0
        for i in sel:
            i = int(i)
            p = built.params.slice(i, i + 1)
            w = None if built.water is None else built.water.slice(i, i + 1)
            sub = replace(built, params=p, water=w)
            xc, yc, r, n_eval = _run_levels(sub, config, method)
            total += n_eval
            res = _evaluate_candidates(
                sub, config, method,
                np.array([xc]), np.array([yc]), np.array([r]),
            )
            fss.append(float(res.fs[0, 0]))
            xcs.append(xc)
            ycs.append(yc)
            rrs.append(r)
            fls.append(int(res.flags[0, 0]))
        return SearchResult(
            fs=np.asarray(fss),
            xc=np.asarray(xcs),
            yc=np.asarray(ycs),
            r=np.asarray(rrs),
            flags=np.asarray(fls, dtype=np.int64),
            method=method.name,
            mode="per_sample",
            n_evaluations=total,
            levels=config.levels,
        )

    raise ValueError("mode must be 'shared' or 'per_sample'")
