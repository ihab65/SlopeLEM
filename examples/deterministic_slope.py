"""Deterministic critical-circle search on the Fredlund & Krahn (1977) Case 1."""

import numpy as np

import slopelem as sl

FT = 0.3048
PSF = 0.0478803
PCF = 0.157087


def main() -> None:
    ground_x = np.array([0.0, 58.0, 138.0, 170.0]) * FT
    ground_y = np.array([60.0, 60.0, 20.0, 20.0]) * FT

    model = (
        sl.SlopeModel()
        .ground(ground_x, ground_y)
        .add_layer(15.0 * FT, material=0)
        .soils(c=600.0 * PSF, phi_deg=20.0, gamma=120.0 * PCF)
        .slide_direction("with_x")
        .slices(120)
        .build()
    )

    config = sl.SearchConfig(
        xc_range=(0.0, 140.0 * FT),
        yc_range=(0.0, 140.0 * FT),
        r_range=(10.0 * FT, 140.0 * FT),
        levels=8,
    )

    for method in ("bishop", "fellenius"):
        result = model.search(config, method=method, mode="shared")
        print(
            f"{method:>10s}: FS = {result.fs[0]:.4f}  "
            f"circle(xc={result.xc[0]:.2f}, yc={result.yc[0]:.2f}, "
            f"r={result.r[0]:.2f}) m"
        )


if __name__ == "__main__":
    main()
