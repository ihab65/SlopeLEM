import numpy as np
import pytest

from reference.benchmarks import (
    BISHOP_PUBLISHED,
    FELLENIUS_PUBLISHED,
    build_case1,
    fredlund_krahn_case1,
)


def test_bishop_reproduces_fredlund_krahn_case1():
    built = build_case1(n_slices=120)
    cfg = fredlund_krahn_case1()["search_cfg"]
    result = built.search(cfg, "bishop", mode="shared")
    fs = float(result.fs[0])
    assert np.isfinite(fs)
    # Idealised geometry from the figure; allow ~8% for transcription/search.
    assert abs(fs - BISHOP_PUBLISHED) / BISHOP_PUBLISHED < 0.08


def test_fellenius_reproduces_fredlund_krahn_case1():
    built = build_case1(n_slices=120)
    cfg = fredlund_krahn_case1()["search_cfg"]
    result = built.search(cfg, "fellenius", mode="shared")
    fs = float(result.fs[0])
    assert np.isfinite(fs)
    assert abs(fs - FELLENIUS_PUBLISHED) / FELLENIUS_PUBLISHED < 0.08


def test_bishop_more_optimistic_than_fellenius():
    built = build_case1(n_slices=120)
    cfg = fredlund_krahn_case1()["search_cfg"]
    bishop = float(built.search(cfg, "bishop").fs[0])
    fellenius = float(built.search(cfg, "fellenius").fs[0])
    assert bishop > fellenius
