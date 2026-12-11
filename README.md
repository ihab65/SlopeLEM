# slopelem

Fast, vectorized limit-equilibrium slope stability engine built on NumPy.
Evaluates the **Simplified Bishop** and **Fellenius (ordinary)** methods over a
batched `(N, K, M)` tensor: `N` parameter samples, `K` trial circles and `M`
slices per circle, across `L` stratigraphic layers.

Designed for deterministic factor-of-safety analysis, Monte Carlo / LHS
uncertainty quantification, and high-throughput likelihood evaluation.

## Install

```bash
uv sync --extra dev
```

## Quick start

```python
import numpy as np
import slopelem as sl

model = (
    sl.SlopeModel()
    .ground([0, 10, 30, 40], [20, 20, 0, 0])   # crest flat, 2:1 slope, toe flat
    .add_layer(0.0, material=0)                 # layer bottom / bedrock
    .soils(c=10.0, phi_deg=25.0, gamma=18.0)    # SI: kPa, deg, kN/m^3
    .slide_direction("with_x")
    .slices(100)
    .build()
)

config = sl.SearchConfig(
    xc_range=(0.0, 40.0), yc_range=(0.0, 40.0), r_range=(5.0, 40.0)
)
result = model.search(config, method="bishop")
print(result.fs)          # critical FS per sample
print(result.xc, result.r)
```

Evaluate an explicit batch of circles with `model.evaluate((xc, yc, r))`, where
the arrays are shape `(K,)` (shared) or `(N, K)` (per-sample).

## Probabilistic / `stochops` integration

`slopelem` owns the vectorization; feed it samples from any source:

```python
params = sl.ParamSpace.from_dicts(rows)   # rows: list[dict] with c/phi_deg/gamma[/gamma_sat]
built = (sl.SlopeModel().ground(...).add_layer(...)
         .soils(params=params).slide_direction("with_x").build())
```

`from_dicts` accepts `stochops`-style `list[dict]` samples unchanged.

## Design

- **Builder layer** (`SlopeModel`) validates and normalizes user input once.
- **Tensor kernel** is stateless and operates on `float64` NumPy arrays with
  fixed axis semantics (`B` geometry batch, `K` circles, `M` slices, `L` layers).
- Geometry is computed once and soil parameters are fused late, so `N` samples
  broadcast across shared geometry with zero replication.
- Per-pair Bishop convergence with active-set compaction; memory-bounded
  chunking that accounts for the `(B, K, M, L)` tensor when `B == N`.
- Invalid circles never raise: they are masked to `inf` with a diagnostic
  bitmask (`slopelem.Flags`).

## Validation

`tests/reference/oracle.py` is an independent scalar Bishop/Fellenius
implementation derived from slice vertical-force and moment equilibrium and
solved with bisection (not the compact formula). The test-suite checks the
vectorized kernel against it to `1e-6`, the `phi' = 0` closed form, and the
Fredlund & Krahn (1977) Case 1 published factors of safety (Bishop 2.080,
Fellenius 1.928) on an idealised Fig. 8 geometry.

```bash
uv run pytest -q
uv run python examples/deterministic_slope.py
```

## Methods & units

- `method="bishop"` (Simplified Bishop) and `method="fellenius"`.
- Circular slip surfaces only (v1).
- SI units throughout (kPa, kN/m^3, m); unit weight of water configurable via
  `SlopeModel.gamma_w` (default 9.81 kN/m^3).
