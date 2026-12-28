"""Difference between the FVM and the particle velocity on the outer FVM boundary.

The mixed boundary condition prescribes the normal velocity and leaves the
tangential velocity to the FVM. A small difference to the particles there is the
interface error of the coupling; one of the order of the flow speed signals an
unstable boundary condition or two wakes that have separated.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np

from openonda.core.parallel import collective_phase

from .boundary import outflow_faces, reference_speed
from .reporting import format_coupler_log

if TYPE_CHECKING:
    from .boundary import BoundaryFaces
    from .domain import CoupledDomain

logger = logging.getLogger("openonda.coupler")

FACE_SIDES = ("x-", "x+", "y-", "y+", "z-", "z+")


class BoundaryMismatchError(RuntimeError):
    """The FVM velocity on the outer boundary differs too much from the particle velocity."""


def _sides(face_normal: np.ndarray) -> np.ndarray:
    """Return the index in ``FACE_SIDES`` of the axis direction closest to each normal."""
    axis = np.argmax(np.abs(face_normal), axis=1)
    return 2 * axis + (face_normal[np.arange(len(face_normal)), axis] > 0.0)


def face_side_rms(face_normal: np.ndarray, values: np.ndarray) -> dict[str, float]:
    """Return the RMS of a face value on each side of the outer FVM boundary that has faces.

    Parameters
    ----------
    face_normal : numpy.ndarray
        Unit normals of the faces in body axes, shape ``(n, 3)``, so that a side
        of the box keeps its name while the mesh turns.
    values : numpy.ndarray
        Value on each face, shape ``(n,)``.
    """
    side = _sides(face_normal)
    return {
        name: float(np.sqrt(np.mean(np.square(values[side == index]))))
        for index, name in enumerate(FACE_SIDES)
        if np.any(side == index)
    }


def _mean_and_maximum(values: np.ndarray, speed: float) -> tuple[float, float]:
    """Return the mean and the maximum of a face value over a speed, zero without faces."""
    if not len(values):
        return 0.0, 0.0
    return float(np.mean(values) / speed), float(np.max(values) / speed)


def _face_location(faces: BoundaryFaces, difference: np.ndarray, index: int) -> str:
    """Describe a face and its velocity difference, in body coordinates and body axes."""
    name = FACE_SIDES[int(_sides(faces.normal[index : index + 1])[0])]
    side = name[0] + ("max" if name[1] == "+" else "min")
    centre, velocity = (
        np.array2string(values[index], precision=4, suppress_small=True)
        for values in (faces.centre, difference)
    )
    return f"face at {centre} m ({side} side), velocity difference {velocity} m/s"


def _check_side_rms(domain: CoupledDomain, side_rms: dict[str, float]) -> None:
    """Warn or stop when the RMS mismatch over a whole side grows.

    This RMS measures the difference of the two wakes at the boundary; on a
    single face the mismatch can reach the flow speed while a turbulent
    structure crosses it.
    """
    config = domain.config
    side, value = max(side_rms.items(), key=lambda item: item[1])
    limit = config.boundary_mismatch_rms_limit
    if limit is not None and value > limit:
        raise BoundaryMismatchError(
            f"The RMS difference of the FVM and particle velocities on the {side} side of the "
            f"outer boundary is {value:.3g} times the reference speed (limit {limit:g}) at "
            f"t = {domain.time:.6g} s: the two wakes differ over the whole side"
        )
    warning = config.boundary_mismatch_rms_warning
    if warning is not None and value > warning:
        logger.warning(
            format_coupler_log(
                "boundary mismatch over a face side",
                ("side", side),
                ("rms mismatch", f"{value:.3e}", "U_ref"),
                ("warning above", f"{warning:.3e}", "U_ref"),
            )
        )


def _check_largest_mismatch(
    domain: CoupledDomain, difference: np.ndarray, magnitude: np.ndarray, speed: float
) -> None:
    """Warn or stop when the mismatch on a single face is not physical.

    ``difference`` is the velocity difference in body axes in m/s, ``magnitude``
    its size and ``speed`` the reference speed.
    """
    config = domain.config
    index = int(np.argmax(magnitude))
    ratio = float(magnitude[index] / speed)
    limit = config.boundary_mismatch_limit
    if limit is not None and ratio > limit:
        raise BoundaryMismatchError(
            f"The FVM velocity on the outer boundary differs from the particle velocity by "
            f"{ratio:.3g} times the reference speed {speed:.4g} m/s (limit {limit:g}) "
            f"at t = {domain.time:.6g} s: "
            + _face_location(domain.body_faces, difference, index)
            + ". The FVM boundary condition or the boundary data are unstable there; check the "
            "outer-patch cells (mesh the box with coupling patches) and the coupling interval."
        )
    warning = config.boundary_mismatch_warning
    if warning is None or ratio <= warning:
        return
    # One warning per doubling keeps the log of a slowly drifting case readable.
    level = int(np.floor(np.log2(ratio / warning)))
    if level > domain.boundary_mismatch_warning_level:
        domain.boundary_mismatch_warning_level = level
        logger.warning(
            format_coupler_log(
                "boundary mismatch",
                ("velocity mismatch, max", f"{ratio:.3e}", "U_ref"),
                ("location", _face_location(domain.body_faces, difference, index)),
            )
        )


def check_boundary_mismatch(
    domain: CoupledDomain, fvm_velocity: np.ndarray, particle_velocity: np.ndarray
) -> None:
    """Record the velocity mismatch on the outer FVM boundary and compare it with its limits.

    Parameters
    ----------
    domain : CoupledDomain
        FVM domain; its ``boundary_mismatch_diagnostics`` take the result.
    fvm_velocity, particle_velocity : numpy.ndarray
        Inertial velocities on the outer faces in m/s, shape ``(n, 3)``.

    Raises
    ------
    BoundaryMismatchError
        If the mismatch exceeds ``boundary_mismatch_limit`` on a face or
        ``boundary_mismatch_rms_limit`` over a side.
    """
    difference = fvm_velocity - particle_velocity
    magnitude = np.linalg.norm(difference, axis=1)
    normal_part = np.abs(np.einsum("ij,ij->i", difference, domain.faces.normal))
    speed = reference_speed(domain, particle_velocity)
    faces = domain.body_faces
    outflow = outflow_faces(faces.centre, domain.freestream_velocity, domain.fvm_domain_bounds)
    side_rms = face_side_rms(faces.normal, magnitude / speed)

    mean, maximum = _mean_and_maximum(magnitude, speed)
    _, maximum_normal = _mean_and_maximum(normal_part, speed)
    mean_outflow, maximum_outflow = _mean_and_maximum(magnitude[outflow], speed)
    domain.boundary_mismatch_diagnostics = {
        "mean_velocity_mismatch": mean,
        "maximum_velocity_mismatch": maximum,
        "maximum_normal_velocity_mismatch": maximum_normal,
        "mean_outflow_velocity_mismatch": mean_outflow,
        "maximum_outflow_velocity_mismatch": maximum_outflow,
        **{f"rms_velocity_mismatch_{side}": value for side, value in side_rms.items()},
    }
    by_side = " ".join(f"{side} {value:.2e}" for side, value in side_rms.items())
    logger.info(
        format_coupler_log(
            "fvm boundary data",
            ("velocity mismatch, mean", f"{mean:.3e}", "U_ref"),
            ("velocity mismatch, max", f"{maximum:.3e}", "U_ref"),
            ("normal mismatch, max", f"{maximum_normal:.3e}", "U_ref"),
            ("outflow mismatch, mean", f"{mean_outflow:.3e}", "U_ref"),
            ("outflow mismatch, max", f"{maximum_outflow:.3e}", "U_ref"),
            ("velocity mismatch, rms by face side", by_side, "U_ref"),
        )
    )
    _check_side_rms(domain, side_rms)
    _check_largest_mismatch(domain, domain.frame.vectors_to_body(difference), magnitude, speed)


def compare_boundary_velocity(domain: CoupledDomain, particle_velocity: np.ndarray) -> None:
    """Compare the FVM velocity on the outer boundary with the particle velocity (collective).

    Raises
    ------
    RuntimeError
        On all ranks, if the mismatch exceeds a limit; see :func:`check_boundary_mismatch`.
    """
    fvm_velocity = domain.fvm_solver.gather_boundary_face_velocity(
        domain.config.outer_boundary_patch
    )
    with collective_phase(domain.comm, "boundary mismatch"):
        if domain.is_root:
            check_boundary_mismatch(domain, fvm_velocity, particle_velocity)


__all__ = [
    "BoundaryMismatchError",
    "check_boundary_mismatch",
    "compare_boundary_velocity",
    "face_side_rms",
]
