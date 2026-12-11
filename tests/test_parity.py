import numpy as np
import pytest

from reference.benchmarks import layered_water_case
from reference.oracle import oracle_fs


@pytest.mark.parametrize("method", ["bishop", "fellenius"])
def test_kernel_matches_independent_oracle(method):
    n_slices = 240
    built, spec, circles = layered_water_case(n_slices=n_slices)
    res = built.evaluate(
        circles, method, max_iter=300, tol=1e-12, m_min=0.0
    )
    assert np.all(np.isfinite(res.fs))
    for k, (xc, yc, r) in enumerate(circles):
        ref = oracle_fs(
            spec["ground_x"], spec["ground_y"], spec["boundaries"],
            spec["layer_mat"], spec["c"], spec["phi_deg"], spec["gamma"],
            xc, yc, r, n_slices=n_slices, slope_sign=1,
            gamma_sat=spec["gamma_sat"], water=spec["water"], method=method,
            bottom=spec["bottom"],
        )
        assert np.isfinite(ref)
        np.testing.assert_allclose(res.fs[0, k], ref, rtol=1e-6, atol=1e-8)
