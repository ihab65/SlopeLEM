import numpy as np

from reference.benchmarks import build_case1, fredlund_krahn_case1, layered_water_case


def test_chunked_equals_unchunked():
    built = build_case1(n_slices=80)
    xc = np.linspace(20.0, 45.0, 8)
    yc = np.linspace(15.0, 35.0, 8)
    r = np.linspace(10.0, 35.0, 8)
    circles = (xc, yc, r)
    big = built.evaluate(circles, "bishop", memory_budget=10**9)
    tiny = built.evaluate(circles, "bishop", memory_budget=2048)
    np.testing.assert_allclose(big.fs, tiny.fs, rtol=0.0, atol=0.0)
    np.testing.assert_array_equal(big.flags, tiny.flags)


def test_shared_search_returns_finite_critical_circle():
    built = build_case1(n_slices=100)
    cfg = fredlund_krahn_case1()["search_cfg"]
    result = built.search(cfg, "bishop", mode="shared")
    assert result.fs.shape == (1,)
    assert np.isfinite(result.fs[0])
    assert result.flags[0] == 0
    assert result.xc.shape == (1,) and result.r.shape == (1,)


def test_per_sample_reference_on_subsample():
    built, _, _ = layered_water_case(n_slices=80)
    cfg = fredlund_krahn_case1()["search_cfg"]
    cfg = type(cfg)(
        xc_range=(0.0, 80.0),
        yc_range=(0.0, 60.0),
        r_range=(5.0, 60.0),
        levels=4,
        grid=(5, 5, 5),
    )
    result = built.search(cfg, "bishop", mode="per_sample", max_samples=1)
    assert result.mode == "per_sample"
    assert result.fs.shape == (1,)
    assert np.isfinite(result.fs[0])
