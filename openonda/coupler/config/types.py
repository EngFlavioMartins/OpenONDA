"""Coupling settings and coupled backups of an FVM--VPM simulation."""

from dataclasses import asdict, dataclass, field, fields

import numpy as np

from openonda.core.forcing import VelocityRamp
from openonda.core.schedules import EverySteps, EveryTime, FinalOnly, Schedule

__all__ = ["DOMAIN_SETTINGS", "Backup", "CouplerConfig", "differing_shared_settings"]

# Interface depths in particle spacings, from the interface sensitivity study of
# tutorials/coupled_fvm_vpm/01_cylinder_shedding_flow: the inset of the transfer surface from
# the outer FVM boundary, and the depths below the transfer surface where the blending weight
# starts to rise (end of the zero-weight layer) and reaches one (start of the replacement region).
TRANSFER_INSET_SPACINGS = 8.75
BLEND_START_SPACINGS = 2.0
BLEND_END_SPACINGS = 6.0
# Explicit transfer bounds may miss the band inset by this much, in particle spacings: the mesher
# can place the outer FVM boundary about one cell beyond the box a case asks for.
BAND_INSET_TOLERANCE_SPACINGS = 1.5


DOMAIN_SETTINGS = frozenset(
    (
        "transfer_region_bounds",
        "transfer_inset_spacings",
        "blend_start_depth",
        "blend_end_depth",
        "band_blending_weight",
        "band_inset_spacings",
        "transfer_removal_threshold",
        "circulation_budget_limit",
        "wall_circulation_ratio_bounds",
        "outer_boundary_patch",
        "boundary_mismatch_rms_warning",
        "boundary_mismatch_rms_limit",
        "boundary_mismatch_warning",
        "boundary_mismatch_limit",
    )
)
"""CouplerConfig settings of one FVM domain: its transfer region, blending, outer boundary and
the checks of its boundary data. The others belong to the shared particle set and clock."""


@dataclass(frozen=True, slots=True)
class Backup:
    """Coupled restart backups ``solution/coupled/coupled_{step:06d}/``.

    One coupled backup holds the FVM fields, the particles and the boundary
    data of one coupling step, and the FVM and particle frames of that time.

    Parameters
    ----------
    schedule : EverySteps, EveryTime, FinalOnly or None, default=None
        Coupling steps with a backup. ``EverySteps(n)`` counts accepted shared
        steps; ``EveryTime`` selects fixed physical-time intervals. ``None``
        writes no periodic backups.
    write_at_end : bool, default=True
        Write a backup of the last coupling step when the run ends.
    """

    schedule: Schedule | None = None
    write_at_end: bool = True

    def __post_init__(self) -> None:
        if self.schedule is not None and not isinstance(
            self.schedule, EverySteps | EveryTime | FinalOnly
        ):
            raise TypeError("Backup.schedule must be EverySteps, EveryTime, FinalOnly or None")
        if not isinstance(self.write_at_end, bool):
            raise TypeError("Backup.write_at_end must be a bool")


@dataclass(frozen=True, slots=True)
class CouplerConfig:
    """Vorticity transfer, coupling iterations and backups of the FVM--VPM coupling.

    The FVM and VPM cases set viscosity, density, geometry, mesh and particle
    resolution and the time steps; the coupled solver checks that they agree.
    Particle strengths are integrated vorticity, in m^3/s. The vorticity transfer
    requires GBD diffusion with an absolute vorticity threshold.
    """

    freestream_velocity: tuple[float, float, float] = (1.0, 0.0, 0.0)
    """Cartesian free-stream velocity in m/s; must equal ``VPMCase.numerics.freestream_velocity``,
    whose default is (0, 0, 0)."""
    freestream: VelocityRamp | None = None
    """Optional free-stream velocity history; part of the restart configuration."""
    transfer_region_bounds: tuple[float, float, float, float, float, float] | None = None
    """Transfer-region bounds (xmin, xmax, ymin, ymax, zmin, zmax), in m.

    ``None`` insets the outer FVM boundary by ``transfer_inset_spacings`` on every face (not on
    slip planes).
    """
    transfer_inset_spacings: float = TRANSFER_INSET_SPACINGS
    """Transfer inset ``L_inset``, from the outer FVM boundary to the transfer surface, in particle
    spacings.

    Used when ``transfer_region_bounds`` is ``None``; the default comes from the interface
    sensitivity study of the cylinder case.
    """
    blend_start_depth: float | None = None
    """Depth ``delta_0`` below the transfer surface where the blending weight starts to rise, in m.

    The zero-weight layer ``0 < d <= delta_0`` keeps its particle vorticity. ``None`` uses
    ``BLEND_START_SPACINGS`` particle spacings, and zero when ``blend_end_depth`` is zero.
    """
    blend_end_depth: float | None = None
    """Depth ``delta_1`` below the transfer surface where the blending weight reaches one, in m.

    Deeper lies the replacement region, where FVM vorticity replaces the particle vorticity.
    ``None`` uses ``BLEND_END_SPACINGS`` particle spacings; zero disables blending, so the FVM
    vorticity replaces the particle vorticity everywhere inside the transfer surface.
    """
    band_blending_weight: float = 0.0
    """Blending weight ``w`` of the outer band, in [0, 1). A positive value moves the transfer
    surface out to ``band_inset_spacings`` from the outer FVM boundary and blends the particles of
    the band between it and the replacement region toward the FVM vorticity with weight ``w``, so
    the particles that supply the boundary data follow the FVM wake. Zero leaves the band to the
    particles alone."""
    band_inset_spacings: float = 3.0
    """Inset of the transfer surface when ``band_blending_weight`` is positive, in particle
    spacings: the zero-weight layer next to the outer FVM boundary, at least three spacings, so the
    boundary data never return the FVM's own boundary cells."""
    transfer_removal_threshold: float = 0.05
    """Removal threshold ``tau_transfer`` of the replacement region, in 1/s. The strength threshold
    ``tau_transfer h^3`` must be at least the absolute GBD threshold of the VPM, in m^3/s.

    The smooth threshold removes the same fraction of a node's strength at every transfer, so the
    threshold of an interval dt is ``tau_transfer h^3 sqrt(U dt / h)``: the same removal per
    convective time ``h / U`` at any interval, never below the GBD threshold."""
    transfer_diagnostic_interval_steps: int = 10
    """Accepted transfers between two entries of the transfer log; positive."""
    max_moment_correction_fraction: float = 0.08
    """Largest moment correction, as a fraction of the transferred strength L1 norm, in (0, 1]."""
    circulation_budget_limit: float | None = 0.02
    """Largest difference between the total strength emitted in the replacement region and the
    FVM total strength there, as a fraction of the FVM strength L1 norm; above it the transfer
    stops before it changes the particles. ``None`` disables the check."""
    wall_circulation_ratio_bounds: tuple[float, float] | None = (0.97, 1.03)
    """Bounds of the near-wall circulation ratio, emitted over FVM total strength within three
    particle spacings of a wall, checked where the net near-wall FVM circulation exceeds 5 % of its
    L1 norm (a lifting body); outside them the transfer stops. ``None`` disables the check.

    The transfer assigns the FVM circulation exactly, so only the weak-strength removal moves the
    ratio from one: on the NACA 4412 wing start-up it shifts the net near-wall circulation by
    9e-4 of its L1 norm, at most 2 % of the ratio where the check applies."""
    particle_net_strength_warning: float | None = 1.0e-3
    """Net vortex strength of the whole particle set, as a fraction of its L1 norm, above which each
    transfer logs a warning. A healthy three-dimensional run stays near 1e-4. ``None`` disables it."""
    particle_net_strength_limit: float | None = None
    """The same fraction above which the run stops; ``None`` (default) only warns."""
    outer_boundary_patch: str = "numericalBoundary"
    """Mesh patch of the outer FVM boundary, which receives the normal velocity and the normal
    gradient of the tangential velocity."""
    max_coupling_iterations: int = 6
    """Largest number of coupling iterations at a fixed VPM predictor; above one, FVM output must
    fall on coupling times.

    The interface sensitivity study of the cylinder case compares a single iteration with
    iterations converged to the tolerances below.
    """
    stop_on_unconverged_coupling: bool = False
    """Stop the run when the coupling iterations reach ``max_coupling_iterations`` without meeting
    the tolerances; otherwise the interval is accepted with the last boundary data the FVM used,
    and a warning is logged."""
    normal_velocity_tolerance: float = 1.0e-5
    """Tolerance of the area-weighted RMS normal-velocity residual, relative to the free-stream
    speed U."""
    normal_gradient_tolerance: float = 1.0e-5
    """Tolerance of the area-weighted RMS normal-gradient residual, relative to U/h with h the
    particle spacing."""
    boundary_data_extrapolation: str = "linear"
    """First estimate of the end-of-interval boundary data: ``"linear"`` extrapolates the
    corrections of the last two intervals, ``"constant"`` reuses the last one."""
    boundary_mismatch_rms_warning: float | None = 0.03
    """RMS tangential FVM-particle velocity mismatch over one side of the outer FVM boundary, in
    units of the reference speed, above which the coupler logs a warning. ``None`` disables it."""
    boundary_mismatch_rms_limit: float | None = 0.1
    """The same RMS above which the run stops with an error naming the side. Coupled runs keep
    0.001-0.01 through their shedding, reach about 0.016 while an impulsively started wake leaves
    the box, and up to 0.03 on a downstream side that a lifting wake crosses; the limit leaves a
    factor of three above that. ``None`` disables the check."""
    boundary_mismatch_warning: float | None = 0.2
    """Tangential FVM-particle velocity mismatch on the outer FVM boundary, in units of the
    reference speed, above which the coupler logs a warning with the face location; ``None``
    disables it. The mixed condition prescribes the normal velocity on every face, so the mismatch
    is the tangential velocity that the condition leaves to the FVM."""
    boundary_mismatch_limit: float | None = 1.0
    """Mismatch, in units of the reference speed, above which the run stops with an error
    naming the face. A mismatch of the order of the flow speed is not physical; it signals
    an unstable boundary condition or corrupted boundary data. ``None`` disables the check."""
    backup: Backup = field(default_factory=Backup)
    """Coupled restart backups."""

    def __post_init__(self) -> None:
        velocity = np.asarray(self.freestream_velocity, dtype=np.float64)
        if velocity.shape != (3,) or not np.all(np.isfinite(velocity)):
            raise ValueError("freestream_velocity must be a finite three-component vector")
        object.__setattr__(self, "freestream_velocity", tuple(float(v) for v in velocity))
        if self.freestream is not None and not isinstance(self.freestream, VelocityRamp):
            raise TypeError("freestream must be a VelocityRamp or None")
        if self.transfer_region_bounds is not None:
            bounds = np.asarray(self.transfer_region_bounds, dtype=np.float64)
            if bounds.shape != (6,) or not np.all(np.isfinite(bounds)):
                raise ValueError("transfer_region_bounds must contain six finite bounds")
            if np.any(bounds[1::2] <= bounds[::2]):
                raise ValueError(
                    "Each transfer_region_bounds upper bound must exceed its lower bound"
                )
            object.__setattr__(self, "transfer_region_bounds", tuple(float(v) for v in bounds))
        for name in ("max_coupling_iterations", "transfer_diagnostic_interval_steps"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.boundary_data_extrapolation not in ("linear", "constant"):
            raise ValueError("boundary_data_extrapolation must be 'linear' or 'constant'")
        for name in ("normal_velocity_tolerance", "normal_gradient_tolerance"):
            value = getattr(self, name)
            if not np.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} must be finite and positive")
        for name in ("blend_start_depth", "blend_end_depth", "transfer_removal_threshold"):
            value = getattr(self, name)
            if value is not None and (not np.isfinite(value) or value < 0.0):
                raise ValueError(f"{name} must be finite and non-negative")
        if self.blend_end_depth == 0.0 and self.blend_start_depth not in (None, 0.0):
            raise ValueError("blend_start_depth must be zero when blend_end_depth is zero")
        if (
            self.blend_start_depth is not None
            and self.blend_end_depth is not None
            and self.blend_end_depth > 0.0
            and self.blend_start_depth >= self.blend_end_depth
        ):
            raise ValueError("blend_start_depth must be smaller than blend_end_depth")
        if not np.isfinite(self.band_blending_weight) or not 0.0 <= self.band_blending_weight < 1.0:
            raise ValueError("band_blending_weight must lie in [0, 1)")
        if self.band_blending_weight > 0.0 and not (
            3.0 <= self.band_inset_spacings < self.transfer_inset_spacings
        ):
            raise ValueError(
                "band_inset_spacings must be at least 3 and smaller than transfer_inset_spacings"
            )
        if not np.isfinite(self.transfer_inset_spacings) or self.transfer_inset_spacings < 0.0:
            raise ValueError("transfer_inset_spacings must be finite and non-negative")
        if not np.isfinite(self.max_moment_correction_fraction) or not (
            0.0 < self.max_moment_correction_fraction <= 1.0
        ):
            raise ValueError("max_moment_correction_fraction must lie in (0, 1]")
        for name in (
            "boundary_mismatch_warning",
            "boundary_mismatch_limit",
            "boundary_mismatch_rms_warning",
            "boundary_mismatch_rms_limit",
            "circulation_budget_limit",
            "particle_net_strength_warning",
            "particle_net_strength_limit",
        ):
            value = getattr(self, name)
            if value is not None and (not np.isfinite(value) or value <= 0.0):
                raise ValueError(f"{name} must be finite and positive, or None")
        if (
            self.boundary_mismatch_rms_warning is not None
            and self.boundary_mismatch_rms_limit is not None
            and self.boundary_mismatch_rms_warning > self.boundary_mismatch_rms_limit
        ):
            raise ValueError(
                "boundary_mismatch_rms_warning must not exceed boundary_mismatch_rms_limit"
            )
        if (
            self.boundary_mismatch_warning is not None
            and self.boundary_mismatch_limit is not None
            and self.boundary_mismatch_warning > self.boundary_mismatch_limit
        ):
            raise ValueError("boundary_mismatch_warning must not exceed boundary_mismatch_limit")
        if self.wall_circulation_ratio_bounds is not None:
            bounds = tuple(float(v) for v in self.wall_circulation_ratio_bounds)
            if (
                len(bounds) != 2
                or not np.all(np.isfinite(bounds))
                or not 0.0 < bounds[0] < 1.0 < bounds[1]
            ):
                raise ValueError("wall_circulation_ratio_bounds must hold 0 < lower < 1 < upper")
            object.__setattr__(self, "wall_circulation_ratio_bounds", bounds)
        if not isinstance(self.backup, Backup):
            raise TypeError("backup must be a coupler Backup")

    @property
    def freestream_velocity_vector(self) -> np.ndarray:
        """Return the Cartesian free-stream vector in m/s."""
        return np.asarray(self.freestream_velocity, dtype=np.float64)

    @property
    def maximum_freestream_speed(self) -> float:
        """Return the largest free-stream speed of the run in m/s.

        A velocity ramp blends its two end velocities monotonically, so the largest
        speed is at one of them.
        """
        speeds = [float(np.linalg.norm(self.freestream_velocity_vector))]
        if self.freestream is not None:
            speeds += [
                float(np.linalg.norm(self.freestream.initial)),
                float(np.linalg.norm(self.freestream.final)),
            ]
        return max(speeds)

    def transfer_region(
        self, fvm_domain_bounds: tuple | np.ndarray, particle_spacing: float, slip_planes: bool
    ) -> np.ndarray:
        """Transfer-region bounds in m, inset from the outer FVM boundary when none are given.

        Slip planes bound a planar flow in z, so the default inset leaves them in place.
        """
        if self.transfer_region_bounds is not None:
            return np.asarray(self.transfer_region_bounds, dtype=np.float64)
        spacings = (
            self.band_inset_spacings
            if self.band_blending_weight > 0.0
            else self.transfer_inset_spacings
        )
        inset = spacings * float(particle_spacing)
        offsets = np.array([inset, -inset] * 3)
        if slip_planes:
            offsets[4:6] = 0.0
        return np.asarray(fvm_domain_bounds, dtype=np.float64) + offsets

    def blend_depths(self, particle_spacing: float) -> tuple[float, float]:
        """Blending depths ``(delta_0, delta_1)`` in m, from the particle spacing when unset."""
        spacing = float(particle_spacing)
        end = BLEND_END_SPACINGS * spacing if self.blend_end_depth is None else self.blend_end_depth
        if self.blend_start_depth is not None:
            start = self.blend_start_depth
        else:
            start = 0.0 if end == 0.0 else BLEND_START_SPACINGS * spacing
        if end > 0.0 and start >= end:
            raise ValueError(
                f"blend_start_depth {start:g} m must be smaller than blend_end_depth {end:g} m"
            )
        return float(start), float(end)

    def band_depth(self, particle_spacing: float) -> float:
        """Depth in m below the transfer surface where the band ends and the ramp to one begins.

        It keeps the replacement region where ``transfer_inset_spacings`` places it.
        """
        start, _ = self.blend_depths(particle_spacing)
        if self.band_blending_weight == 0.0:
            return 0.0
        return (self.transfer_inset_spacings - self.band_inset_spacings) * float(
            particle_spacing
        ) + start

    def validate_transfer_region(
        self, fvm_domain_bounds: tuple | np.ndarray, particle_spacing: float, slip_planes: bool
    ) -> None:
        """Require the transfer region to lie inside the FVM domain and to hold a replacement region.

        The replacement region, where the blending weight is one, lies deeper than ``delta_1`` below
        the transfer surface (deeper than the band and its ramp with ``band_blending_weight``).
        Without it no transfer replaces particle vorticity by FVM vorticity, and the circulation
        budget of the replacement region checks nothing. Slip planes do not bound it.
        """
        outer = np.asarray(fvm_domain_bounds, dtype=np.float64)
        inner = self.transfer_region(outer, particle_spacing, slip_planes)
        if np.any(inner[::2] < outer[::2]) or np.any(inner[1::2] > outer[1::2]):
            raise ValueError("transfer_region_bounds must be contained within the FVM domain")
        if np.any(inner[1::2] <= inner[::2]):
            raise ValueError("the transfer inset leaves no transfer region inside the FVM domain")
        if self.band_blending_weight > 0.0 and self.transfer_region_bounds is not None:
            self._validate_band_inset(outer, inner, particle_spacing, slip_planes)
        start, end = self.blend_depths(particle_spacing)
        if end == 0.0:
            return
        depth = (
            end
            if self.band_blending_weight == 0.0
            else self.band_depth(particle_spacing) + (end - start)
        )
        half_extent = 0.5 * (inner[1::2] - inner[::2])
        for axis in range(2 if slip_planes else 3):
            if half_extent[axis] <= depth:
                name = "xyz"[axis]
                raise ValueError(
                    f"the transfer layout leaves no replacement region: along {name} the transfer "
                    f"region reaches {half_extent[axis]:.4g} m below its surface, and the blending "
                    f"weight reaches one only {depth:.4g} m below it. No particle is replaced by "
                    f"FVM vorticity. Enlarge the FVM domain along {name}, or reduce "
                    "transfer_inset_spacings or the blending depths, or set transfer_region_bounds"
                )

    def _validate_band_inset(
        self, outer: np.ndarray, inner: np.ndarray, particle_spacing: float, slip_planes: bool
    ) -> None:
        """Require explicit bounds at ``band_inset_spacings`` from the outer FVM boundary.

        :meth:`band_depth` measures the band from there. Bounds left at
        ``transfer_inset_spacings`` would move the replacement region inward by the width of the
        band without notice.
        """
        n_axes = 2 if slip_planes else 3
        inset = np.column_stack((inner[::2] - outer[::2], outer[1::2] - inner[1::2]))[:n_axes]
        spacings = inset / float(particle_spacing)
        wrong = np.abs(spacings - self.band_inset_spacings) > BAND_INSET_TOLERANCE_SPACINGS
        if np.any(wrong):
            faces = ", ".join(
                f"{'xyz'[axis]}{('min', 'max')[side]} {spacings[axis, side]:.3g}"
                for axis, side in np.argwhere(wrong)
            )
            raise ValueError(
                "with band_blending_weight > 0, transfer_region_bounds must lie "
                f"band_inset_spacings = {self.band_inset_spacings:g} particle spacings inside the "
                f"outer FVM boundary (within {BAND_INSET_TOLERANCE_SPACINGS:g}), but the inset is "
                f"{faces}. The replacement region would shrink. Move the bounds out, or leave "
                "transfer_region_bounds unset"
            )

    def to_dict(self) -> dict[str, object]:
        """Return the settings that change the solution, for restart validation.

        The backup schedule, the interval of the full transfer diagnostics and the
        warnings and stops only select outputs or stop a run, and are left out.
        """
        values = {item.name: getattr(self, item.name) for item in fields(self)}
        for name in (
            "backup",
            "transfer_diagnostic_interval_steps",
            "boundary_mismatch_warning",
            "boundary_mismatch_limit",
            "boundary_mismatch_rms_warning",
            "boundary_mismatch_rms_limit",
            "circulation_budget_limit",
            "wall_circulation_ratio_bounds",
            "particle_net_strength_warning",
            "particle_net_strength_limit",
            "stop_on_unconverged_coupling",
        ):
            del values[name]
        values["freestream_velocity"] = list(self.freestream_velocity)
        values["freestream"] = None if self.freestream is None else asdict(self.freestream)
        if self.transfer_region_bounds is not None:
            values["transfer_region_bounds"] = dict(
                zip(
                    ("xmin", "xmax", "ymin", "ymax", "zmin", "zmax"),
                    self.transfer_region_bounds,
                    strict=True,
                )
            )
        return {"coupler": values}


def differing_shared_settings(configs) -> list[str]:
    """Return the shared settings (outside DOMAIN_SETTINGS) that differ between ``configs``."""
    first, *others = configs
    return [
        item.name
        for item in fields(CouplerConfig)
        if item.name not in DOMAIN_SETTINGS
        and any(getattr(other, item.name) != getattr(first, item.name) for other in others)
    ]
