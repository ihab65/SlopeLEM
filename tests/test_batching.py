from dataclasses import replace

import numpy as np

import slopelem as sl


def _build_batch(n_samples: int = 3, n_slices: int = 100):
    gx = np.array([0.0, 20.0, 60.0, 80.0])
    gy = np.array([30.0, 30.0, 10.0, 10.0])
    rows = []
    for i in range(n_samples):
        rows.append(
            {
                "c": [14.0 + i, 7.0 + i],
                "phi_deg": [25.0, 18.0],
                "gamma": [18.0, 19.0],
                "gamma_sat": [20.0, 21.0],
            }
        )
    params = sl.ParamSpace.from_dicts(rows)
    built = (
        sl.SlopeModel()
        .ground(gx, gy)
        .add_layer(8.0, material=0)
        .add_layer(0.0, material=1)
        .soils(params=params)
        .water_table(
            (np.array([0.0, 80.0]), np.array([12.0, 6.0])),
            high=(np.array([0.0, 80.0]), np.array([15.0, 9.0])),
            w=np.linspace(0.0, 0.6, n_samples),
        )
        .slide_direction("with_x")
        .slices(n_slices)
        .build()
    )
    circles = [
        (30.0, 35.0, 30.0),
        (35.0, 32.0, 32.0),
        (32.0, 36.0, 32.0),
    ]
    return built, circles


def test_batch_equals_scalar_loop():
    built, circles = _build_batch()
    full = built.evaluate(circles, "bishop", tol=1e-10, max_iter=200)
    assert full.fs.shape == (3, 3)
    for i in range(3):
        sub = replace(
            built,
            params=built.params.slice(i, i + 1),
            water=built.water.slice(i, i + 1),
        )
        single = sub.evaluate(circles, "bishop", tol=1e-10, max_iter=200)
        np.testing.assert_allclose(full.fs[i], single.fs[0], rtol=1e-12, atol=1e-12)


def test_per_sample_circles_match_shared():
    built, circles = _build_batch()
    xc = np.array([c[0] for c in circles])
    yc = np.array([c[1] for c in circles])
    r = np.array([c[2] for c in circles])
    shared = built.evaluate((xc, yc, r), "bishop")
    per_sample = built.evaluate(
        (np.broadcast_to(xc, (3, 3)), np.broadcast_to(yc, (3, 3)), np.broadcast_to(r, (3, 3))),
        "bishop",
    )
    assert per_sample.xc.shape == (3, 3)
    np.testing.assert_allclose(per_sample.fs, shared.fs, rtol=1e-12, atol=1e-12)


def test_shared_result_shape():
    built, circles = _build_batch()
    res = built.evaluate(circles, "fellenius")
    assert res.fs.shape == (3, 3)
    assert res.valid_mask.shape == (3, 3)
