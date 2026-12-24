"""Boundary data of the outer FVM boundary: net flux, first estimate and residuals."""

from types import SimpleNamespace

import numpy as np
import pytest

from openonda.coupler import boundary
from openonda.coupler.boundary import BoundaryData, BoundaryFaces, correct_net_flux
from openonda.coupler.coupling_iteration import boundary_residuals, first_estimate
from openonda.coupler.domain import BoundaryCorrection
from openonda.coupler.solver import CoupledSolver

NORMALS = np.vstack([-np.eye(3), np.eye(3)])
AREAS = np.array([1.0, 2.0, 3.0, 1.0, 2.0, 3.0])
FACES = BoundaryFaces(0.5 * NORMALS, NORMALS, AREAS)
STREAM = np.tile([1.0, 0.2, 0.0], (6, 1))


def _data(velocity, gradient=0.0):
    """Return boundary data with a uniform normal gradient."""
    return BoundaryData.from_velocity(velocity, np.full((6, 3), gradient), NORMALS)


def _flux(velocity):
    return float(np.sum(np.einsum("ij,ij->i", velocity, NORMALS) * AREAS))


def test_difference_of_boundary_data_is_that_of_its_arrays():
    change = _data(2.0 * STREAM, 3.0) - _data(STREAM, 1.0)
    np.testing.assert_allclose(change.velocity, STREAM)
    np.testing.assert_allclose(change.normal_velocity, np.einsum("ij,ij->i", STREAM, NORMALS))
    np.testing.assert_allclose(change.normal_gradient, 2.0)


def test_small_net_flux_is_removed_by_a_uniform_normal_velocity():
    raw = STREAM + 1.0e-3 * NORMALS
    velocity, record = correct_net_flux(raw, FACES, freestream_speed=1.0, tolerance=1.0e-2)
    assert abs(_flux(velocity)) < 1.0e-14
    np.testing.assert_allclose(velocity, STREAM, atol=1.0e-14)
    assert record["raw_mismatch"] == pytest.approx(1.0e-3 * AREAS.sum())


def test_target_flux_of_a_deforming_body_is_carried():
    source = 0.4 * NORMALS / AREAS[:, None]
    target = _flux(source) + 0.12
    velocity, _ = correct_net_flux(
        STREAM,
        FACES,
        freestream_speed=1.0,
        tolerance=1.0e-6,
        target_flux=target,
        source_velocity=source,
    )
    assert _flux(velocity) == pytest.approx(target)
    np.testing.assert_allclose(velocity - STREAM - source, 0.01 * NORMALS, atol=1.0e-14)


def test_large_net_flux_stops_the_run():
    with pytest.raises(RuntimeError, match="net flux|mass"):
        correct_net_flux(STREAM + 0.1 * NORMALS, FACES, freestream_speed=1.0, tolerance=1.0e-2)


def _domain(extrapolation="linear", **corrections):
    """Return a fixed domain whose next interval lasts 0.3 s."""
    return SimpleNamespace(
        coupler=SimpleNamespace(vpm_time_step_size=0.3),
        config=SimpleNamespace(boundary_data_extrapolation=extrapolation),
        faces=FACES,
        body_faces=FACES,
        **({"correction": None, "previous_correction": None} | corrections),
    )


def _correction(interval, rate):
    """Return a correction whose velocity and gradient change at ``rate`` over an interval."""
    velocity = np.tile([rate, 0.0, 0.0], (6, 1)) * interval
    return BoundaryCorrection(_data(velocity, rate * interval), interval)


def test_first_estimate_without_a_correction_is_the_predictor():
    predictor = _data(STREAM)
    assert first_estimate(_domain(), predictor) is predictor


@pytest.mark.parametrize("extrapolation, rate", [("constant", 3.0), ("linear", 5.0)])
def test_first_estimate_extrapolates_the_rates_of_unequal_intervals(extrapolation, rate):
    """The rates 2 and 3 of intervals of 0.1 and 0.1 s reach 5 at the middle of the next 0.3 s."""
    domain = _domain(
        extrapolation,
        correction=_correction(0.1, 3.0),
        previous_correction=_correction(0.1, 2.0),
    )
    estimate = first_estimate(domain, _data(STREAM))
    np.testing.assert_allclose(estimate.velocity - STREAM, np.tile([0.3 * rate, 0, 0], (6, 1)))
    np.testing.assert_allclose(estimate.normal_gradient, 0.3 * rate)
    np.testing.assert_allclose(
        estimate.normal_velocity, np.einsum("ij,ij->i", estimate.velocity, NORMALS)
    )


def test_residuals_are_area_weighted_and_scaled_by_their_tolerances():
    change = np.zeros((6, 3))
    change[5] = [0.0, 0.0, 0.2]  # the z+ side, a quarter of the area
    record = boundary_residuals(_domain(), _data(STREAM + change), _data(STREAM), (0.05, 1.0))
    assert record["normal_velocity_residual"] == pytest.approx(0.1)
    assert record["scaled_residual"] == pytest.approx(2.0)
    assert not record["converged"]
    assert record["scaled_residual_by_side"]["z+"] == pytest.approx(4.0)
    assert record["scaled_residual_by_side"]["x-"] == 0.0


def _still_fluid(monkeypatch, *, particle_velocity, freestream):
    """Evaluate the boundary data of a mesh that starts to move, in the inertial frame."""
    velocity = np.tile(np.asarray(particle_velocity, dtype=float), (6, 1))
    monkeypatch.setattr(
        boundary.target_fields,
        "compute_velocity_and_tangential_normal_gradient_at_points",
        lambda *_, **__: (velocity, np.zeros((6, 3))),
    )
    monkeypatch.setattr(
        boundary, "boundary_induction_summary", lambda *_, **__: {"execution_backend": None}
    )
    coupler = SimpleNamespace(
        vpm_solver=SimpleNamespace(physics=None, particles=None, vlm_solver=None, time=0.0),
        vpm_particle_spacing=0.1,
        freestream_velocity=np.asarray(freestream, dtype=float),
    )
    coupler.absolute_freestream_velocity = coupler.freestream_velocity
    coupler.inertial_boundary_velocity = lambda value: CoupledSolver.inertial_boundary_velocity(
        coupler, value
    )
    domain = SimpleNamespace(
        coupler=coupler,
        faces=FACES,
        body_faces=FACES,
        fvm_domain_bounds=np.array([-0.5, 0.5] * 3),
        # The mesh moves at 1 m/s along x.
        freestream_velocity=coupler.freestream_velocity - [1.0, 0.0, 0.0],
        boundary_induction_diagnostics={},
        outer_flux_target=lambda time: 0.0,
        outer_source_velocity=lambda points, time: None,
    )
    return boundary.evaluate_boundary_data(domain, predictor=True)


def test_bodies_may_start_to_move_in_still_fluid(monkeypatch):
    """Without a free stream a particle velocity of zero is a valid start of several domains."""
    data = _still_fluid(monkeypatch, particle_velocity=[0, 0, 0], freestream=[0, 0, 0])
    np.testing.assert_array_equal(data.velocity, 0.0)


def test_zero_particle_velocity_in_a_free_stream_stops_the_run(monkeypatch):
    with pytest.raises(RuntimeError, match="is zero"):
        _still_fluid(monkeypatch, particle_velocity=[0, 0, 0], freestream=[2.0, 0, 0])
