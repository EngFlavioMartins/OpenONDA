"""Interface shared by the VPM induction backends.

An evaluation gets the complete particle state of one Runge-Kutta stage and writes into
fields that the caller owns. A backend reads nothing but that state.
"""

from __future__ import annotations

from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Protocol, cast

from ...runtime.device_fields import TaichiDataType, TaichiField

if TYPE_CHECKING:
    from ...kernels.base import RadialVortexKernel
    from ..engine import PhysicsEngine

StretchingScheme = Literal["direct", "transposed", "mixed"]
STRETCHING_MODES = {"direct": 0, "transposed": 1, "mixed": 2}


def validate_stretching_scheme(scheme: str) -> StretchingScheme:
    """Check the vortex-strength stretching formulation and return it.

    Parameters
    ----------
    scheme : str
        ``"direct"``, ``"transposed"`` or ``"mixed"``, in lower case: the discrete form of
        ``dGamma/dt``. It does not select an induction backend.

    Returns
    -------
    StretchingScheme
        ``scheme``, typed as the literal used by backend constructors.

    Raises
    ------
    ValueError
        If ``scheme`` is not one of the three formulations.
    """
    if scheme not in STRETCHING_MODES:
        raise ValueError(
            f"stretching_scheme must be 'direct', 'transposed', or 'mixed'; got {scheme!r}"
        )
    return cast(StretchingScheme, scheme)


@dataclass(frozen=True, slots=True)
class StageState:
    """Particle sources of one Runge-Kutta stage; the caller keeps the fields alive.

    Attributes
    ----------
    position : ti.Field
        Vector field with logical shape ``(count, 3)`` in m.
    vortex_strength : ti.Field
        Vector field with logical shape ``(count, 3)`` in m^3/s, the particle strength
        ``Gamma = omega * V``.
    core_radius : ti.Field
        Scalar field with logical shape ``(count,)`` in m.
    count : int
        Number of active particles. The fields are longer; an evaluator reads and writes
        only the entries ``[0:count)``.
    time : float, default=0.0
        Physical stage time in s, for time-dependent closures and diagnostics.
    stage_index : int or None, default=None
        Zero-based stage within the trial step, ``None`` outside the integrator. Two stages
        at the same time can hold different particles, so the time does not identify a stage.
    accepted_revision : int or None, default=None
        ``Particles.state_revision`` when these sources are the accepted particles at that
        revision, as in the first stage. Their self-induced field may be reused until the
        revision changes. ``None`` marks a temporary state.
    """

    position: TaichiField
    vortex_strength: TaichiField
    core_radius: TaichiField
    count: int
    time: float = 0.0
    stage_index: int | None = None
    accepted_revision: int | None = None


@dataclass(frozen=True, slots=True)
class StageRates:
    """Fields that receive the rates of one induction evaluation.

    Attributes
    ----------
    velocity : ti.Field
        Output with logical shape ``(count, 3)`` in m/s.
    vortex_strength_rate : ti.Field
        Output with logical shape ``(count, 3)`` in m^3/s^2, the stretching rate of the
        particle strength in the selected formulation.
    velocity_gradient : ti.Field or None, default=None
        Optional output with logical shape ``(count, 3, 3)`` in 1/s.
    strength_rate_enabled : bool, default=True
        Whether the caller uses the strength rate. A backend writes zeros when it is false,
        so that no values of an earlier stage remain.
    """

    velocity: TaichiField
    vortex_strength_rate: TaichiField
    velocity_gradient: TaichiField | None = None
    strength_rate_enabled: bool = True


class InductionMethod(Protocol):
    """Protocol implemented by every VPM velocity-induction backend.

    ``evaluate_stage`` serves the particles advected by the Runge-Kutta integrator;
    ``evaluate_targets`` serves probes, coupling points and boundary elements. The class
    attributes let the case validation reject an unsupported kernel, device or precision
    before a run begins. ``method`` is the name of the backend in logs and restart records.
    """

    method: str
    supported_kernels: ClassVar[frozenset[str]]
    supported_devices: ClassVar[frozenset[str]]
    supports_f64: ClassVar[bool]
    stretching_scheme: StretchingScheme
    kernel: RadialVortexKernel

    def configuration(self) -> dict[str, Any]:
        """Return the settings that determine the computed velocity.

        The mapping holds JSON values. It is part of the restart record: a
        backup is refused when the current backend differs in any entry, so
        every setting that changes the result belongs here.
        """

    def build(self) -> InductionMethod:
        """Return a fresh unbound backend with the same settings."""

    def bind(
        self, physics: PhysicsEngine, *, kernel: RadialVortexKernel | None = None
    ) -> InductionMethod:
        """Bind the backend to ``physics`` and allocate its device storage.

        Without ``kernel`` the backend evaluates the kernel named by
        ``physics.particle_kernel``.
        """

    def estimated_workspace_bytes(self, max_n_particles: int) -> int:
        """Return the approximate device memory of the backend for a particle capacity."""

    def evaluate_stage(
        self,
        *,
        position: TaichiField,
        vortex_strength: TaichiField,
        core_radius: TaichiField,
        count: int,
        velocity_out: TaichiField,
        vortex_strength_rate_out: TaichiField,
        velocity_gradient_out: TaichiField | None = None,
        strength_rate_enabled: bool = True,
    ) -> None:
        """Evaluate particle velocity and stretching rate for one stage.

        The velocity gradient includes the skew part that a regularized particle induces at its
        own centre, which the vorticity diagnostics and the relaxation need. A particle's own
        velocity and stretching are zero.

        Parameters
        ----------
        position, vortex_strength, core_radius : ti.Field
            Stage sources with logical shapes ``(count, 3)``, ``(count, 3)`` and ``(count,)``
            in m, m^3/s and m. They are not modified.
        count : int
            Number of active particles; later entries of the fields are ignored.
        velocity_out : ti.Field
            ``(count, 3)`` output in m/s.
        vortex_strength_rate_out : ti.Field
            ``(count, 3)`` output in m^3/s^2.
        velocity_gradient_out : ti.Field or None, default=None
            Optional ``(count, 3, 3)`` output in 1/s.
        strength_rate_enabled : bool, default=True
            If false, the strength rate is written as zero.

        Notes
        -----
        Asking for the gradient leaves velocity and strength rate unchanged bit for bit, so
        one evaluation of an accepted state can answer every later request at that state.

        Raises
        ------
        ValueError
            If a count, shape, precision, kernel or device is not supported.
        """

    def evaluate_targets(
        self,
        *,
        target_position: TaichiField,
        source_position: TaichiField,
        source_vortex_strength: TaichiField,
        source_core_radius: TaichiField,
        target_velocity: TaichiField | None,
        target_velocity_gradient: TaichiField | None,
        target_count: int,
        source_count: int,
        include_freestream: bool,
        background_velocity: TaichiField,
    ) -> None:
        """Evaluate the velocity and velocity gradient of the sources at arbitrary targets.

        Parameters
        ----------
        target_position : ti.Field
            Target coordinates with logical shape ``(target_count, 3)`` in m.
        source_position, source_vortex_strength, source_core_radius : ti.Field
            Sources with logical shapes ``(source_count, 3)``, ``(source_count, 3)`` and
            ``(source_count,)`` in m, m^3/s and m.
        target_velocity : ti.Field or None
            Optional ``(target_count, 3)`` output in m/s.
        target_velocity_gradient : ti.Field or None
            Optional ``(target_count, 3, 3)`` output in 1/s.
        target_count, source_count : int
            Number of active targets and sources; later entries of the fields are ignored.
        include_freestream : bool
            Whether to add ``background_velocity`` to the velocity.
        background_velocity : array_like
            Freestream velocity vector in m/s.

        Raises
        ------
        ValueError
            If no output is requested, a count is invalid, or the backend does not support the
            request.
        """

    def fixed_source_targets(
        self,
        position: TaichiField,
        vortex_strength: TaichiField,
        core_radius: TaichiField,
        count: int,
    ) -> AbstractContextManager[None]:
        """Return a scope in which :meth:`evaluate_targets` meets only these sources.

        The caller does not change the sources inside the scope, so a backend with a
        source hierarchy builds it once for all batches of a query.
        """

    def evaluate_gaussian_source_vorticity(
        self,
        *,
        position: TaichiField,
        vortex_strength: TaichiField,
        core_radius: TaichiField,
        count: int,
        vorticity_out: TaichiField,
    ) -> None:
        """Evaluate the f32 vorticity of Gaussian cores at the supplied sources.

        The sum includes the source itself and uses the mean core radius of each pair.
        Images and the background flow are not part of it.
        """


__all__ = [
    "InductionMethod",
    "StageRates",
    "StageState",
    "StretchingScheme",
    "TaichiDataType",
    "TaichiField",
]
