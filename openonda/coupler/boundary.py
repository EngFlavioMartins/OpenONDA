"""Boundary data of the outer FVM boundary, evaluated from the particles."""

from __future__ import annotations

from dataclasses import dataclass
import logging
import time
from typing import TYPE_CHECKING

import numpy as np

from openonda.vpm.physics import target_fields

from .records import boundary_induction_summary
from .reporting import format_coupler_log

if TYPE_CHECKING:
    from .domain import CoupledDomain

logger = logging.getLogger("openonda.coupler")

_MAX_BOUNDARY_FLUX_TOLERANCE = 1.0e-2
_BOUNDARY_FLUX_QUADRATURE_FACTOR = 2.0
# Particle speed, relative to the free stream, below which the whole field counts as zero.
_ZERO_FIELD_FRACTION = 1.0e-6

COUPLING_PATCH_SKEW_LIMIT = 0.05
"""Largest owner-to-face tangential offset, relative to the normal distance, of a
coupling-grade outer patch."""


@dataclass(frozen=True, slots=True)
class BoundaryFaces:
    """Faces of the outer FVM boundary; only the root rank holds rows.

    Attributes
    ----------
    centre, normal : numpy.ndarray
        Face centres in m and unit normals out of the FVM domain, shape ``(n, 3)``.
    area : numpy.ndarray
        Face areas in m^2, shape ``(n,)``.
    """

    centre: np.ndarray
    normal: np.ndarray
    area: np.ndarray


@dataclass(frozen=True, slots=True)
class BoundaryData:
    """Boundary data of one FVM domain at one time; only the root rank holds rows.

    The arrays are replaced as a whole and never changed in place.

    Attributes
    ----------
    velocity : numpy.ndarray
        Velocity on each face in the inertial frame in m/s, shape ``(n, 3)``.
    normal_velocity : numpy.ndarray
        Component of ``velocity`` along the face normal in m/s, shape ``(n,)``.
    normal_gradient : numpy.ndarray
        Normal gradient of the tangential velocity in 1/s, shape ``(n, 3)``.
    """

    velocity: np.ndarray
    normal_velocity: np.ndarray
    normal_gradient: np.ndarray

    @classmethod
    def empty(cls) -> BoundaryData:
        """Return boundary data without faces, for the ranks without particles."""
        return cls(np.empty((0, 3)), np.empty(0), np.empty((0, 3)))

    @classmethod
    def from_velocity(
        cls, velocity: np.ndarray, normal_gradient: np.ndarray, face_normal: np.ndarray
    ) -> BoundaryData:
        """Return the boundary data of a face velocity, with its normal component."""
        return cls(velocity, np.einsum("ij,ij->i", velocity, face_normal), normal_gradient)

    def __sub__(self, other: BoundaryData) -> BoundaryData:
        """Return the difference of two sets of boundary data on the same faces."""
        return BoundaryData(
            self.velocity - other.velocity,
            self.normal_velocity - other.normal_velocity,
            self.normal_gradient - other.normal_gradient,
        )


def boundary_flux_tolerance(particle_spacing: float, fvm_domain_bounds: np.ndarray) -> float:
    """Return the largest accepted net flux of the particle velocity through the outer boundary.

    The face-centre values form a second-order surface quadrature, so the net
    flux relative to the flux scale of the boundary falls as ``(h/L_FVM)^2``. A
    factor of two leaves room for its coefficient, which depends on the flow;
    the ceiling of one percent still stops a run whose particle field has a
    substantial net flux.

    Parameters
    ----------
    particle_spacing : float
        Particle spacing ``h`` in m.
    fvm_domain_bounds : numpy.ndarray
        Bounds (xmin, xmax, ymin, ymax, zmin, zmax) of the FVM domain in m; its
        shortest side is ``L_FVM``.

    Returns
    -------
    float
        Net flux relative to the velocity scale times the boundary area.
    """
    if not np.isfinite(particle_spacing) or particle_spacing <= 0.0:
        raise ValueError("particle_spacing must be finite and positive")
    bounds = np.asarray(fvm_domain_bounds, dtype=np.float64).reshape(6)
    length = float(np.min(bounds[1::2] - bounds[::2]))
    if length <= 0.0:
        raise ValueError("the FVM domain extents must be positive")
    second_order = _BOUNDARY_FLUX_QUADRATURE_FACTOR * (particle_spacing / length) ** 2
    round_off = 4096.0 * np.finfo(float).eps
    return float(max(round_off, min(second_order, _MAX_BOUNDARY_FLUX_TOLERANCE)))


def _net_flux(velocity: np.ndarray, faces: BoundaryFaces) -> float:
    """Return the volume flux in m^3/s of a face velocity out of the boundary."""
    return float(np.dot(np.einsum("ij,ij->i", velocity, faces.normal), faces.area))


def correct_net_flux(
    velocity: np.ndarray,
    faces: BoundaryFaces,
    *,
    freestream_speed: float,
    tolerance: float,
    target_flux: float = 0.0,
    source_velocity: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Remove the net flux of a particle velocity by a uniform normal velocity.

    Parameters
    ----------
    velocity : numpy.ndarray
        Particle velocity on each face in m/s, shape ``(n, 3)``.
    faces : BoundaryFaces
        Faces of the outer FVM boundary.
    freestream_speed : float
        Free-stream speed in m/s; the flux scale uses it or the RMS face speed,
        whichever is larger.
    tolerance : float
        Largest accepted net flux, relative to the velocity scale times the area.
    target_flux : float, default=0.0
        Net outflow in m^3/s that the boundary has to carry: the rate of change
        of the volume of deforming bodies. The particles hold no such source, so
        their own net flux is tested without it.
    source_velocity : numpy.ndarray, optional
        Velocity in m/s of the source flow that carries ``target_flux``, shape
        ``(n, 3)``. The uniform correction takes what remains.

    Returns
    -------
    tuple[numpy.ndarray, dict[str, float]]
        Corrected velocity, and the flux before and after the correction.

    Raises
    ------
    RuntimeError
        If the net flux exceeds the tolerance: the correction would then hide an
        error of the particle velocity.
    """
    raw_flux = _net_flux(velocity, faces)
    total_area = float(np.sum(faces.area))
    rms_speed = float(np.sqrt(np.mean(np.einsum("ij,ij->i", velocity, velocity))))
    scale = max(freestream_speed, rms_speed, np.finfo(float).tiny) * total_area
    raw_relative = abs(raw_flux) / scale
    if raw_relative > tolerance:
        raise RuntimeError(
            "The particle velocity has a significant net flux through the outer FVM "
            f"boundary: |integral(u.n dA)|/(U_scale A_FVM)={raw_relative:.3e}, "
            f"tolerance={tolerance:.3e}. The flux correction would hide an error "
            "of the particle velocity."
        )
    source_flux = 0.0
    if source_velocity is not None:
        velocity = velocity + source_velocity
        source_flux = _net_flux(source_velocity, faces)
    correction = (raw_flux + source_flux - target_flux) / total_area
    velocity = velocity - correction * faces.normal
    residual_flux = _net_flux(velocity, faces) - target_flux
    logger.info(
        format_coupler_log(
            "vpm boundary flux",
            ("raw flux", f"{raw_flux:.3e}", "m^3/s"),
            ("relative to boundary velocity scale", f"{raw_relative:.3e}"),
            ("acceptance limit", f"{tolerance:.3e}"),
            ("correction, normal velocity", f"{correction:.3e}", "m/s"),
            ("residual flux", f"{residual_flux:.3e}", "m^3/s"),
        )
    )
    return velocity, {
        "raw_mismatch": abs(raw_flux),
        "raw_relative": raw_relative,
        "acceptance_limit": tolerance,
        "applied_correction": abs(correction),
        "corrected_mismatch": abs(residual_flux),
    }


def _outflow_axis_sign(freestream_velocity: np.ndarray) -> tuple[int, float]:
    """Return the coordinate axis closest to the free stream and the sign of the stream along it."""
    axis = int(np.argmax(np.abs(freestream_velocity)))
    return axis, -1.0 if freestream_velocity[axis] < 0.0 else 1.0


def outflow_faces(
    face_centre: np.ndarray, freestream_velocity: np.ndarray, fvm_domain_bounds: np.ndarray
) -> np.ndarray:
    """Return the mask of the faces on the downstream side of the outer FVM boundary.

    A face lies on that side within a round-off of the domain size. Without a
    free stream the side of largest x counts as downstream.
    """
    axis, sign = _outflow_axis_sign(freestream_velocity)
    tolerance = 1.0e-9 * max(1.0, float(np.max(np.abs(fvm_domain_bounds))))
    if sign > 0.0:
        return face_centre[:, axis] >= fvm_domain_bounds[2 * axis + 1] - tolerance
    return face_centre[:, axis] <= fvm_domain_bounds[2 * axis] + tolerance


def _log_outflow_velocity(domain: CoupledDomain, velocity: np.ndarray) -> None:
    """Log the streamwise particle velocity on the downstream side of the outer FVM boundary."""
    freestream = domain.freestream_velocity
    mask = outflow_faces(domain.body_faces.centre, freestream, domain.fvm_domain_bounds)
    if not mask.any():
        return
    speed = float(np.linalg.norm(freestream)) + 1.0e-30
    streamwise = velocity[mask] @ (freestream / speed) / speed
    axis, sign = _outflow_axis_sign(freestream)
    logger.info(
        format_coupler_log(
            f"vpm target at outflow, face {'xyz'[axis]}{'+' if sign > 0.0 else '-'}",
            ("faces", f"{int(mask.sum()):,}"),
            ("streamwise velocity, min", f"{streamwise.min():.3f}", "U_inf"),
            ("streamwise velocity, mean", f"{streamwise.mean():.3f}", "U_inf"),
            ("streamwise velocity, max", f"{streamwise.max():.3f}", "U_inf"),
        )
    )


def _record_boundary_induction(domain: CoupledDomain, summary: dict, *, predictor: bool) -> None:
    """Keep the cost of the predictor query and the summed cost of the queries that follow it."""
    if predictor:
        domain.boundary_induction_diagnostics = {"initial": summary}
        return
    refresh = domain.boundary_induction_diagnostics.setdefault(
        "refresh", {"calls": 0, "execution_backends": {}}
    )
    refresh["calls"] += 1
    backend = summary["execution_backend"] or "unspecified"
    counts = refresh["execution_backends"]
    counts[backend] = counts.get(backend, 0) + 1
    for name, value in summary.items():
        if name.endswith("_seconds"):
            refresh[name] = refresh.get(name, 0.0) + value
    refresh["last"] = summary


def evaluate_boundary_data(domain: CoupledDomain, *, predictor: bool) -> BoundaryData:
    """Return the boundary data of a domain from the present particles, on the root rank.

    The net flux of the particle velocity is removed, and the velocity is
    converted to the inertial frame, in which the FVM works on its moving mesh.

    Parameters
    ----------
    domain : CoupledDomain
        FVM domain with its faces at the time of the particles.
    predictor : bool
        Whether the particles are those of the predictor, before any transfer of
        the interval; it only selects the timing record.

    Raises
    ------
    RuntimeError
        If the particle velocity is zero in a free stream or has a net flux.
    """
    coupler = domain.coupler
    vpm = coupler.vpm_solver
    faces = domain.faces
    started = time.perf_counter()
    velocity, normal_gradient = (
        target_fields.compute_velocity_and_tangential_normal_gradient_at_points(
            vpm.physics,
            vpm.particles,
            vpm.vlm_solver,
            vpm.time,
            faces.centre,
            faces.normal,
            particle_spacing=coupler.vpm_particle_spacing,
        )
    )
    summary = boundary_induction_summary(
        vpm, target_count=len(faces.centre), wall_seconds=time.perf_counter() - started
    )
    _record_boundary_induction(domain, summary, predictor=predictor)
    # The particle velocity contains the free stream of the particle frame.
    particle_freestream_speed = float(np.linalg.norm(coupler.freestream_velocity))
    largest_speed = float(np.max(np.linalg.norm(velocity, axis=1)))
    if largest_speed < _ZERO_FIELD_FRACTION * particle_freestream_speed:
        raise RuntimeError("The particle velocity on the outer FVM boundary is zero")
    velocity, domain.boundary_flux_diagnostics = correct_net_flux(
        velocity,
        faces,
        freestream_speed=float(np.linalg.norm(domain.freestream_velocity)),
        tolerance=boundary_flux_tolerance(coupler.vpm_particle_spacing, domain.fvm_domain_bounds),
        target_flux=domain.outer_flux_target(vpm.time),
        source_velocity=domain.outer_source_velocity(faces.centre, vpm.time),
    )
    _log_outflow_velocity(domain, velocity)
    return BoundaryData.from_velocity(
        coupler.inertial_boundary_velocity(velocity), normal_gradient, faces.normal
    )


def reference_speed(domain: CoupledDomain, face_velocity: np.ndarray) -> float:
    """Return the reference speed of the boundary data in m/s.

    It is the larger of the free-stream speed relative to the mesh and the RMS
    speed of the boundary data, both in the mesh frame: the value is then the
    same for a body that moves through still fluid and a fixed body in a stream,
    and a ramped or zero free stream still has the scale of the flow through the
    boundary. On a rotating mesh the free-stream speed is its RMS over the outer
    faces, which gives a body that starts from rest a scale before any wake
    reaches the boundary.

    Parameters
    ----------
    domain : CoupledDomain
        FVM domain with its outer boundary.
    face_velocity : numpy.ndarray
        Inertial velocity on the outer faces in m/s, shape ``(n, 3)``.
    """
    mesh_velocity = domain.coupler.absolute_freestream_velocity - domain.freestream_velocity
    face = face_velocity - mesh_velocity
    rms = float(np.sqrt(np.mean(np.einsum("ij,ij->i", face, face)))) if len(face) else 0.0
    return max(_relative_freestream_speed(domain), rms, np.finfo(np.float64).tiny)


def _relative_freestream_speed(domain: CoupledDomain) -> float:
    """Return the free-stream speed in m/s relative to the mesh, its RMS over the outer faces."""
    stream = domain.freestream_velocity
    frame = domain.frame
    if not frame.rotates:
        return float(np.linalg.norm(stream))
    # A body that starts from rest moves at the end of the interval, not at its start.
    coupler = domain.coupler
    angular_velocity = frame.angular_velocity(coupler.coupling_time(coupler.step + 1))
    arm = frame.vectors_from_body(domain.body_faces.centre - frame.centre)
    relative = stream - np.cross(angular_velocity, arm)
    return float(np.sqrt(np.mean(np.einsum("ij,ij->i", relative, relative))))


def report_coupling_patch_quality(faces: BoundaryFaces, owner_offset: np.ndarray) -> None:
    """Log the shape of the cells at the outer FVM boundary and warn if they are skewed.

    A coupling-grade patch has planar faces and owner cells along the box axes, so
    the boundary condition does not extrapolate across a skewed cell and the
    vorticity transfer sees a planar interface. ``CartesianMesher`` builds one
    when the sides of the box are declared as coupling patches. On skewed cells the
    mixed condition can become unstable; ``boundary_mismatch_limit`` then stops
    the run.

    Parameters
    ----------
    faces : BoundaryFaces
        Faces of the outer FVM boundary.
    owner_offset : numpy.ndarray
        Vectors in m from the owner-cell centres to the face centres, shape ``(n, 3)``.
    """
    normal = faces.normal
    distance = np.einsum("ij,ij->i", owner_offset, normal)
    tangential = np.linalg.norm(owner_offset - distance[:, None] * normal, axis=1)
    offset_ratio = float(np.max(tangential / np.maximum(distance, 1.0e-300)))
    tilt = float(np.max(1.0 - np.max(np.abs(normal), axis=1)))
    logger.info(
        format_coupler_log(
            "outer boundary cells",
            ("owner offset, tangential / normal, max", f"{offset_ratio:.3e}"),
            ("normal tilt from box axis, max", f"{tilt:.3e}"),
            ("normal distance, min / max", f"{distance.min() / distance.max():.3f}"),
        )
    )
    if offset_ratio > COUPLING_PATCH_SKEW_LIMIT:
        logger.warning(
            format_coupler_log(
                "outer boundary cells are not coupling-grade",
                (
                    "owner offset, tangential / normal, max",
                    f"{offset_ratio:.3f} (limit {COUPLING_PATCH_SKEW_LIMIT:g})",
                ),
                ("normal tilt from box axis, max", f"{tilt:.3e}"),
                (
                    "remedy",
                    "mesh the box with BoxPatches(..., coupling=(name,)) or BoxPatches.coupled(name)",
                ),
            )
        )


__all__ = [
    "BoundaryData",
    "BoundaryFaces",
    "boundary_flux_tolerance",
    "correct_net_flux",
    "evaluate_boundary_data",
    "outflow_faces",
    "reference_speed",
    "report_coupling_patch_quality",
]
