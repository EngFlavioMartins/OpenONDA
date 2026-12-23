"""Butcher tableaux of the explicit Runge-Kutta schemes of the particle solver."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RKTableau:
    """Butcher tableau of an explicit scheme, for particle position and strength alike.

    Parameters
    ----------
    name : str
        Name in the configuration record.
    order : int
        Formal order of accuracy in time.
    a : tuple of tuple of float
        Stage coefficients: ``a[i][j]`` weights the rate of stage ``j`` in the state
        of stage ``i``. Only entries below the diagonal can be non-zero.
    b : tuple of float
        Weights of the stage rates in the step.
    c : tuple of float
        Stage ``i`` is evaluated at ``t + c[i] * dt``.

    Raises
    ------
    ValueError
        If the lengths disagree, the scheme is not explicit, or the order is not positive.
    """

    name: str
    order: int
    a: tuple[tuple[float, ...], ...]
    b: tuple[float, ...]
    c: tuple[float, ...]

    def __post_init__(self) -> None:
        stages = len(self.b)
        if stages == 0 or len(self.a) != stages or len(self.c) != stages:
            raise ValueError("RK tableau arrays must have the same non-zero stage count")
        for row_index, row in enumerate(self.a):
            if len(row) != stages:
                raise ValueError("RK tableau coefficient matrix must be square")
            if any(value != 0.0 for value in row[row_index:]):
                raise ValueError("RK tableau must be explicit")
        if self.order < 1:
            raise ValueError("RK tableau order must be positive")

    @property
    def stages(self) -> int:
        """Number of rate evaluations per step."""
        return len(self.b)


class RK2(RKTableau):
    """Heun's scheme: two stages, second order."""

    def __init__(self) -> None:
        super().__init__(
            name="RK2",
            order=2,
            a=((0.0, 0.0), (1.0, 0.0)),
            b=(0.5, 0.5),
            c=(0.0, 1.0),
        )


class SSPRK3(RKTableau):
    """Strong-stability-preserving scheme: three stages, third order."""

    def __init__(self) -> None:
        super().__init__(
            name="SSPRK3",
            order=3,
            a=((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.25, 0.25, 0.0)),
            b=(1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0),
            c=(0.0, 1.0, 0.5),
        )


class RK4(RKTableau):
    """Classical scheme: four stages, fourth order."""

    def __init__(self) -> None:
        super().__init__(
            name="RK4",
            order=4,
            a=(
                (0.0, 0.0, 0.0, 0.0),
                (0.5, 0.0, 0.0, 0.0),
                (0.0, 0.5, 0.0, 0.0),
                (0.0, 0.0, 1.0, 0.0),
            ),
            b=(1.0 / 6.0, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 6.0),
            c=(0.0, 0.5, 0.5, 1.0),
        )


__all__ = ["RK2", "RK4", "SSPRK3", "RKTableau"]
