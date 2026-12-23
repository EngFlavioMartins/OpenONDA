"""Interface shared by VPM induction backends.

The interface describes rates rather than a particular numerical
algorithm.  A caller supplies the complete temporary RK stage state and owns
the output fields.  Implementations must read only that supplied state.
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
        ``"direct"``, ``"transposed"``, or ``"mixed"``, in lower case. The value
        selects the discrete representation of ``dGamma/dt``; it does not select a
        velocity-induction backend.

    Returns
    -------
    StretchingScheme
        ``scheme``, typed as the literal used by backend constructors.

    Raises
    ------
    ValueError
        If ``scheme`` is not one of the three supported formulations.
    """
    if scheme not in STRETCHING_MODES:
        raise ValueError(
            f"stretching_scheme must be 'direct', 'transposed', or 'mixed'; got {scheme!r}"
        )
    return cast(StretchingScheme, scheme)


@dataclass(frozen=True, slots=True)
class StageState:
    """Immutable view of the particle source state at one RK stage.

    Attributes
    ----------
    position : ti.Field
        Taichi vector field with logical shape ``(count, 3)`` in metres.
    vortex_strength : ti.Field
        Taichi vector field with logical shape ``(count, 3)`` in m^3/s. This
        is the particle-strength vector ``Gamma = omega * V``.
    core_radius : ti.Field
        Taichi scalar field with logical shape ``(count,)`` in metres.
    count : int
        Number of active entries in the fixed-capacity fields. Only the prefix
        ``[0:count)`` may be read or written by an evaluator.
    time : float, default=0.0
        Physical stage time in seconds, used by time-dependent closures or
        diagnostics. Induction itself is otherwise autonomous.
    stage_index : int or None, default=None
        Explicit zero-based RK stage identity within the current trial.  The
        value is ``None`` for ad-hoc field queries outside an integrator.  It
        is separate from physical time because equal-time RK
        stages may carry different temporary particle states.
    accepted_revision : int or None, default=None
        ``Particles.state_revision`` when these sources are exactly the
        accepted particle sources at that revision, for example the first RK
        stage or a refresh of the accepted fields. The self-induced field of
        such a state may be reused until the revision changes. ``None`` marks
        a temporary state.

    Notes
    -----
    These fields are temporary RK-stage values and are not necessarily the
    solver's accepted particle state. The caller keeps the supplied arrays alive and must
    not assume that an evaluator copies them.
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
    """Device fields receiving rates from one induction evaluation.

    Attributes
    ----------
    velocity : ti.Field
        Output field with logical shape ``(count, 3)`` in m/s.
    vortex_strength_rate : ti.Field
        Output field with logical shape ``(count, 3)`` in m^3/s^2. It is the
        selected stretching formulation's rate for particle strength.
    velocity_gradient : ti.Field or None, default=None
        Optional output tensor field with logical shape ``(count, 3, 3)`` in
        1/s. ``None`` means no gradient is requested.
    strength_rate_enabled : bool, default=True
        Whether the caller expects a non-zero strength rate. Backends must
        write zeros when this is false so stale stage data cannot leak into an
        RK update.
    """

    velocity: TaichiField
    vortex_strength_rate: TaichiField
    velocity_gradient: TaichiField | None = None
    strength_rate_enabled: bool = True


class InductionMethod(Protocol):
    """Protocol implemented by every VPM velocity-induction backend.

    A backend reads only the explicitly supplied source stage and writes only
    the caller-owned output fields. ``evaluate_stage`` is used for particles
    advected by the RK integrator; ``evaluate_targets`` is used for probes,
    coupling points, and boundary elements. The class attributes let the case
    validation reject an unsupported kernel, device or precision before a run begins.
    ``method`` is the name of the backend in logs and restart records.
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
        """Evaluate particle velocity and stretching rates for one stage.

        The Jacobian includes the finite skew contribution at every regularized
        source centre, including self. Self velocity and self stretching vanish;
        the curl used by vorticity diagnostics and relaxation does not.

        Parameters
        ----------
        position, vortex_strength, core_radius : object
            Caller-owned Taichi fields containing the stage sources with
            logical shapes ``(count, 3)``, ``(count, 3)``, and ``(count,)``;
            units are m, m^3/s, and m.
        count : int
            Active source count. Capacity entries after this prefix are
            ignored and must not affect the result.
        velocity_out : ti.Field
            ``(count, 3)`` output field in m/s.
        vortex_strength_rate_out : ti.Field
            ``(count, 3)`` output field in m^3/s^2.
        velocity_gradient_out : ti.Field or None, default=None
            Optional ``(count, 3, 3)`` output in 1/s. Backends that do not
            support gradients must reject a non-``None`` request during case
            validation rather than silently returning unrelated data.
        strength_rate_enabled : bool, default=True
            If false, write a zero strength-rate field while still computing
            velocity and any requested gradient.

        Notes
        -----
        The method mutates only the supplied output fields and any documented
        backend cache. It must not mutate the source stage. Requesting the
        gradient in addition must leave velocity and strength rate unchanged
        bit for bit, so one evaluation of an accepted state can answer every
        later request at that state.

        Raises
        ------
        ValueError
            If counts, field shapes, precision, kernel, or device settings
            violate the backend's declared capabilities.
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
        """Evaluate source-induced velocity/gradient at arbitrary targets.

        Parameters
        ----------
        target_position : ti.Field
            Target coordinates with logical shape ``(target_count, 3)`` in m.
        source_position, source_vortex_strength, source_core_radius : object
            Source fields with logical shapes ``(source_count, 3)``,
            ``(source_count, 3)``, and ``(source_count,)`` in m, m^3/s, and m.
        target_velocity : ti.Field or None
            Optional ``(target_count, 3)`` output in m/s.
        target_velocity_gradient : ti.Field or None
            Optional ``(target_count, 3, 3)`` output in 1/s.
        target_count, source_count : int
            Active target and source counts. Fixed-capacity tails are ignored.
        include_freestream : bool
            Add ``background_velocity`` to velocity output when true.
        background_velocity : array_like
            Three-vector freestream in m/s; ignored when
            ``include_freestream`` is false.

        Raises
        ------
        ValueError
            If no output is requested, counts are invalid, or the backend does
            not support arbitrary targets or the requested gradient.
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
