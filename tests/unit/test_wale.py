"""Properties of the WALE eddy-viscosity operator.

The gradient is stored as ``G[i, j] = d u_j / d x_i``.
"""

from __future__ import annotations

import numpy as np

from openonda.fvm.turbulence.wale import WALE_COEFFICIENT, WALEModel, wale_operator


def _loop_operator(g: np.ndarray) -> float:
    """Evaluate the WALE operator of one gradient with explicit index loops."""
    g2 = [[sum(g[i][k] * g[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
    trace = g2[0][0] + g2[1][1] + g2[2][2]
    sd = [
        [0.5 * (g2[i][j] + g2[j][i]) - (trace / 3.0 if i == j else 0.0) for j in range(3)]
        for i in range(3)
    ]
    s = [[0.5 * (g[i][j] + g[j][i]) for j in range(3)] for i in range(3)]
    ss = sum(s[i][j] ** 2 for i in range(3) for j in range(3))
    sdsd = sum(sd[i][j] ** 2 for i in range(3) for j in range(3))
    return sdsd**1.5 / (ss**2.5 + sdsd**1.25)


def _random_gradients() -> np.ndarray:
    return np.random.default_rng(3).standard_normal((200, 3, 3)) * 10.0


def test_pure_shear_gives_zero():
    shear = np.zeros((1, 3, 3))
    shear[0, 1, 0] = 37.0  # du/dy
    assert wale_operator(shear)[0] == 0.0


def test_solid_body_rotation():
    # u = (-omega y, omega x, 0): S = 0, but Sd:Sd does not vanish
    omega = 5.0
    rotation = np.zeros((1, 3, 3))
    rotation[0, 0, 1], rotation[0, 1, 0] = omega, -omega
    expected = (2.0 / 3.0) ** 0.25 * omega
    assert np.isclose(wale_operator(rotation)[0], expected, rtol=1e-12)


def test_random_gradients_match_loop_evaluation():
    gradients = _random_gradients()
    values = wale_operator(gradients)
    loops = np.array([_loop_operator(g) for g in gradients])
    assert np.all(values > 0.0)
    np.testing.assert_allclose(values, loops, rtol=1e-12)


def test_transpose_invariance():
    gradients = _random_gradients()
    np.testing.assert_allclose(
        wale_operator(gradients), wale_operator(np.transpose(gradients, (0, 2, 1))), rtol=1e-12
    )


def test_near_wall_cubic_scaling():
    # No-slip wall at y = 0; v = O(y^2) by continuity, so nu_t ~ y^3
    k = {"a": 3.0, "b": -2.0, "c": 0.7, "d": 1.5, "e": 0.4, "f": 0.9, "h": -0.6}

    def wall_gradient(y: float) -> np.ndarray:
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
    assert abs(slope - 3.0) < 0.05


def test_model_eddy_viscosity():
    gradients = _random_gradients()
    mesh = {"n_cells": 2, "boundary": []}
    geometry = {"cell_volume": np.array([8e-9, 1e-6])}
    model = WALEModel(mesh, geometry)
    gradient = np.concatenate((gradients[:1], np.zeros((1, 3, 3))))
    nu_t = model.compute_eddy_viscosity(np.zeros((2, 3)), gradient)
    delta = 8e-9 ** (1.0 / 3.0)
    assert np.isclose(nu_t[0], (WALE_COEFFICIENT * delta) ** 2 * _loop_operator(gradients[0]))
    assert nu_t[1] == 0.0
