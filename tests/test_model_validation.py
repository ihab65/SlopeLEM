import numpy as np
import pytest

import slopelem as sl


def test_valid_model_builds():
    model = (
        sl.SlopeModel()
        .ground([0.0, 10.0, 20.0, 30.0], [20.0, 20.0, 0.0, 0.0])
        .add_layer(0.0, material=0)
        .soils(c=10.0, phi_deg=25.0, gamma=18.0)
        .slices(40)
    )
    built = model.build()
    assert built.params.n == 1
    assert built.params.p == 1
    assert built.slope_sign == 1
    assert built.n_slices == 40


def test_non_monotone_ground_rejected():
    model = (
        sl.SlopeModel()
        .ground([0.0, 10.0, 20.0, 30.0], [20.0, 10.0, 20.0, 0.0])
        .add_layer(0.0)
        .soils(c=10.0, phi_deg=25.0, gamma=18.0)
    )
    with pytest.raises(ValueError, match="monotone"):
        model.build()


def test_inconsistent_slide_direction_warns():
    model = (
        sl.SlopeModel()
        .ground([0.0, 10.0, 20.0, 30.0], [20.0, 20.0, 0.0, 0.0])
        .add_layer(0.0)
        .soils(c=10.0, phi_deg=25.0, gamma=18.0)
        .slide_direction("against_x")  # terrain actually descends toward +x
    )
    with pytest.warns(UserWarning, match="inconsistent"):
        model.build()


def test_missing_layer_rejected():
    model = (
        sl.SlopeModel()
        .ground([0.0, 10.0, 20.0], [20.0, 10.0, 0.0])
        .soils(c=10.0, phi_deg=25.0, gamma=18.0)
    )
    with pytest.raises(ValueError, match="layer"):
        model.build()


def test_flat_layer_ordering_rejected():
    model = (
        sl.SlopeModel()
        .ground([0.0, 10.0, 20.0], [20.0, 20.0, 0.0])
        .add_layer(5.0, material=0)
        .add_layer(10.0, material=1)  # bottom above previous bottom
        .soils(c=10.0, phi_deg=25.0, gamma=18.0)
    )
    with pytest.raises(ValueError, match="layer"):
        model.build()


def test_paramspace_from_dicts_matches_arrays():
    rows = [
        {"c": [15.0, 8.0], "phi_deg": [25.0, 18.0], "gamma": [18.0, 19.0]},
        {"c": [14.0, 7.0], "phi_deg": [24.0, 17.0], "gamma": [18.5, 19.5]},
    ]
    from_dicts = sl.ParamSpace.from_dicts(rows)
    from_arrays = sl.ParamSpace.from_arrays(
        np.array([[15.0, 8.0], [14.0, 7.0]]),
        np.array([[25.0, 18.0], [24.0, 17.0]]),
        np.array([[18.0, 19.0], [18.5, 19.5]]),
    )
    assert from_dicts.n == 2 and from_dicts.p == 2
    np.testing.assert_allclose(from_dicts.c, from_arrays.c)
    np.testing.assert_allclose(from_dicts.tan_phi, from_arrays.tan_phi)
    np.testing.assert_allclose(from_dicts.gamma, from_arrays.gamma)
