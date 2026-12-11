import numpy as np

import slopelem as sl
from reference.benchmarks import build_case1, fredlund_krahn_case1


def test_valid_circle_has_no_flags():
    built = build_case1(n_slices=120)
    xc, yc, r = fredlund_krahn_case1()["circle"]
    res = built.evaluate((np.array([xc]), np.array([yc]), np.array([r])), "bishop")
    assert np.isfinite(res.fs[0, 0])
    assert int(res.flags[0, 0]) == 0


def test_nonconvergence_is_flagged():
    built = build_case1(n_slices=120)
    xc, yc, r = fredlund_krahn_case1()["circle"]
    res = built.evaluate(
        (np.array([xc]), np.array([yc]), np.array([r])),
        "bishop",
        max_iter=1,
        tol=1e-15,
    )
    assert int(res.flags[0, 0]) & int(sl.Flags.NONCONVERGED)
    assert not np.isfinite(res.fs[0, 0])
