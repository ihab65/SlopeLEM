"""Benchmark fixtures transcribed from Fredlund & Krahn (1977), Fig. 8 / Table 2."""

from __future__ import annotations

import numpy as np

import slopelem as sl

FT = 0.3048          # m per ft
PSF = 0.0478803      # kPa per psf
PCF = 0.157087       # kN/m^3 per pcf

# Published factors of safety for Case 1 (simple 2:1 slope, 40 ft high).
BISHOP_PUBLISHED = 2.080
FELLENIUS_PUBLISHED = 1.928


def fredlund_krahn_case1():
    """Idealised Case 1 geometry (homogeneous, no water)."""
    gx = np.array([0.0, 58.0, 138.0, 170.0]) * FT
    gy = np.array([60.0, 60.0, 20.0, 20.0]) * FT
    bedrock = 15.0 * FT
    return {
        "ground_x": gx,
        "ground_y": gy,
        "bedrock": bedrock,
        "c": np.array([600.0 * PSF]),
        "phi_deg": np.array([20.0]),
        "gamma": np.array([120.0 * PCF]),
        "bottom": np.array([gx[0], gx[-1]]),
        "bedrock_y": np.array([bedrock, bedrock]),
        "search_cfg": sl.SearchConfig(
            xc_range=(0.0, 140.0 * FT),
            yc_range=(0.0, 140.0 * FT),
            r_range=(10.0 * FT, 140.0 * FT),
            levels=8,
            grid=(5, 5, 5),
        ),
        # A representative valid circle (feet): (100, 95, 80).
        "circle": (100.0 * FT, 95.0 * FT, 80.0 * FT),
    }


def build_case1(n_slices: int = 120) -> sl.BuiltSlope:
    case = fredlund_krahn_case1()
    return (
        sl.SlopeModel()
        .ground(case["ground_x"], case["ground_y"])
        .add_layer(case["bedrock"], material=0)
        .soils(c=case["c"], phi_deg=case["phi_deg"], gamma=case["gamma"])
        .slide_direction("with_x")
        .slices(n_slices)
        .build()
    )


def layered_water_case(n_slices: int = 200):
    """A small two-layer slope with a blended phreatic surface.

    Returns everything needed both to build a ``slopelem`` model and to run the
    independent oracle (so the two share identical inputs).
    """
    gx = np.array([0.0, 20.0, 60.0, 80.0])
    gy = np.array([30.0, 30.0, 10.0, 10.0])
    interface = 8.0
    bedrock = 0.0
    boundaries = [
        (gx, gy),
        (np.array([gx[0], gx[-1]]), np.array([interface, interface])),
        (np.array([gx[0], gx[-1]]), np.array([bedrock, bedrock])),
    ]
    layer_mat = np.array([0, 1])
    c = np.array([15.0, 8.0])
    phi = np.array([25.0, 18.0])
    gamma = np.array([18.0, 19.0])
    gamma_sat = np.array([20.0, 21.0])
    w_low = (np.array([0.0, 80.0]), np.array([12.0, 6.0]))
    w_high = (np.array([0.0, 80.0]), np.array([15.0, 9.0]))
    w = 0.3
    circles = [
        (30.0, 35.0, 30.0),
        (35.0, 32.0, 32.0),
        (32.0, 36.0, 32.0),
    ]

    built = (
        sl.SlopeModel()
        .ground(gx, gy)
        .add_layer(interface, material=0)
        .add_layer(bedrock, material=1)
        .soils(c=c, phi_deg=phi, gamma=gamma, gamma_sat=gamma_sat)
        .water_table(w_low, high=w_high, w=w)
        .slide_direction("with_x")
        .slices(n_slices)
        .build()
    )
    oracle = {
        "ground_x": gx,
        "ground_y": gy,
        "boundaries": boundaries,
        "layer_mat": layer_mat,
        "c": c,
        "phi_deg": phi,
        "gamma": gamma,
        "gamma_sat": gamma_sat,
        "water": (w_low[0], w_low[1], w_high[0], w_high[1], w),
        "bottom": bedrock,
    }
    return built, oracle, circles
