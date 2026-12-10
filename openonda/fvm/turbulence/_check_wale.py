"""Checks of the WALE operator (``python -m openonda.fvm.turbulence._check_wale``).

1. Pure shear, u = (a y, 0, 0): zero eddy viscosity.
2. Solid-body rotation about z: S = 0, so nu_t = (C_w Delta)^2 (Sd:Sd)^(1/4) =
   (C_w Delta)^2 (2/3)^(1/4) Omega -- WALE does not vanish there (the sigma model does).
3. A random 3-D gradient: positive, and equal to an independent loop evaluation.
4. The operator is the same for a gradient and its transpose.
5. Near a no-slip wall, u = (a y + b y^2, c y^2, d y + e y^2) with x and z variations of
   order y: nu_t grows as y^3.
6. The model through WALEModel on a two-cell mesh dictionary, and zero gradient -> 0.
Exits non-zero when a check fails.
"""

from __future__ import annotations

import sys

import numpy as np

from .wale import WALE_COEFFICIENT, WALEModel, wale_operator


def _loop_operator(g: np.ndarray) -> float:
    """The WALE operator of one gradient, written out with explicit index loops."""
    g2 = [[sum(g[i][k] * g[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    trace = g2[0][0] + g2[1][1] + g2[2][2]
    sd = [[0.5 * (g2[i][j] + g2[j][i]) - (trace / 3.0 if i == j else 0.0) for j in range(3)] for i in range(3)]
    s = [[0.5 * (g[i][j] + g[j][i]) for j in range(3)] for i in range(3)]
    ss = sum(s[i][j] ** 2 for i in range(3) for j in range(3))
    sdsd = sum(sd[i][j] ** 2 for i in range(3) for j in range(3))
    return sdsd**1.5 / (ss**2.5 + sdsd**1.25)


def main() -> int:
    results = {}
    a = 37.0
    shear = np.zeros((1, 3, 3))
    shear[0, 1, 0] = a  # d u_x / d y, gradient as G[i, j] = d u_j / d x_i
    results["pure shear gives zero"] = wale_operator(shear)[0] == 0.0

    omega = 5.0
    rotation = np.zeros((1, 3, 3))
    rotation[0, 0, 1], rotation[0, 1, 0] = omega, -omega  # u = (-omega y, omega x, 0)
    expected = (2.0 / 3.0) ** 0.25 * omega
    results["solid-body rotation gives (2/3)^(1/4) Omega"] = np.isclose(
        wale_operator(rotation)[0], expected, rtol=1e-12
    )

    rng = np.random.default_rng(3)
    random = rng.standard_normal((200, 3, 3)) * 10.0
    values = wale_operator(random)
    loops = np.array([_loop_operator(g) for g in random])
    results["random gradients: positive"] = bool(np.all(values > 0.0))
    results["random gradients: equal to the loop evaluation"] = np.allclose(values, loops, rtol=1e-12)
    results["gradient and its transpose give the same"] = np.allclose(
        values, wale_operator(np.transpose(random, (0, 2, 1))), rtol=1e-12
    )

    # Near-wall expansion: wall y = 0, no slip; v = O(y^2) by continuity
    coefficients = dict(a=3.0, b=-2.0, c=0.7, d=1.5, e=0.4, f=0.9, h=-0.6)

    def wall_gradient(y: float) -> np.ndarray:
        k = coefficients
        g = np.zeros((3, 3))
        g[1, 0] = k["a"] + 2 * k["b"] * y  # du/dy
        g[1, 1] = 2 * k["c"] * y  # dv/dy
        g[1, 2] = k["d"] + 2 * k["e"] * y  # dw/dy
        g[0, 0] = k["f"] * y  # du/dx
        g[0, 1] = k["h"] * y * y  # dv/dx
        g[2, 2] = -(g[0, 0] + g[1, 1])  # dw/dz from continuity
        return g

    heights = np.array([1e-2, 5e-3, 2.5e-3, 1.25e-3])
    near = wale_operator(np.array([wall_gradient(y) for y in heights]))
    slope = np.polyfit(np.log(heights), np.log(near), 1)[0]
    results[f"near a wall nu_t ~ y^{slope:.3f} (expected 3)"] = abs(slope - 3.0) < 0.05

    mesh = {"n_cells": 2, "boundary": []}
    geometry = {"cell_volume": np.array([8e-9, 1e-6])}
    model = WALEModel(mesh, geometry)
    gradient = np.concatenate((random[:1], np.zeros((1, 3, 3))))
    nu_t = model.compute_eddy_viscosity(np.zeros((2, 3)), gradient)
    delta = 8e-9 ** (1.0 / 3.0)
    results["WALEModel: (C_w Delta)^2 OP, and zero for a zero gradient"] = (
        np.isclose(nu_t[0], (WALE_COEFFICIENT * delta) ** 2 * loops[0], rtol=1e-12) and nu_t[1] == 0.0
    )

    for name, passed in results.items():
        print(f"{'passed' if passed else 'FAILED'}: {name}")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
