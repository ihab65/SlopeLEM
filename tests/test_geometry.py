import numpy as np

import slopelem as sl
from slopelem.geometry import build_geometry
from reference.benchmarks import layered_water_case


def test_layers_tile_the_slice_watertight():
    built, _, circles = layered_water_case(n_slices=150)
    xc = np.array([c[0] for c in circles])
    yc = np.array([c[1] for c in circles])
    r = np.array([c[2] for c in circles])
    geom = build_geometry(
        built.ground_x,
        built.ground_y,
        list(built.boundaries),
        built.layer_mat,
        xc[None, :],
        yc[None, :],
        r[None, :],
        built.n_slices,
        built.slope_sign,
    )
    ok = geom.circle_flags == 0
    assert ok.any()
    span = geom.y_ground - geom.y_base
    np.testing.assert_allclose(geom.h.sum(axis=-1)[ok], span[ok], atol=1e-9)


def test_material_index_in_range():
    built, _, circles = layered_water_case(n_slices=100)
    res = built.evaluate(circles, "bishop")
    assert np.all(res.flags == 0)
    xc = np.array([c[0] for c in circles])
    yc = np.array([c[1] for c in circles])
    r = np.array([c[2] for c in circles])
    geom = build_geometry(
        built.ground_x, built.ground_y, list(built.boundaries), built.layer_mat,
        xc[None, :], yc[None, :], r[None, :], built.n_slices, built.slope_sign,
    )
    assert np.all(geom.mat_idx >= 0)
    assert np.all(geom.mat_idx < len(built.layer_mat))


def test_circle_outside_domain_is_flagged():
    built, _, _ = layered_water_case(n_slices=50)
    res = built.evaluate((np.array([1e4]), np.array([1e4]), np.array([5.0])), "bishop")
    assert not np.isfinite(res.fs).any()
    assert np.all(res.flags & int(sl.Flags.INVALID_INTERSECTION))
