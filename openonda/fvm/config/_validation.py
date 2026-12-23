"""Scalar, vector and schedule checks shared by the FVM configuration classes."""

from __future__ import annotations

import math
from numbers import Real
from typing import Any

import numpy as np

from openonda.core.schedules import EverySteps, EveryTime, FinalOnly


def finite_real(
    name: str,
    value: Any,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    strict_minimum: bool = False,
) -> float:
    """Return ``value`` as a finite float inside the given range."""
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} must be a real number")
    normalized = float(value)
    if not math.isfinite(normalized):
        raise ValueError(f"{name} must be finite")
    if minimum is not None:
        invalid = normalized <= minimum if strict_minimum else normalized < minimum
        if invalid:
            relation = ">" if strict_minimum else ">="
            raise ValueError(f"{name} must be {relation} {minimum}")
    if maximum is not None and normalized > maximum:
        raise ValueError(f"{name} must be <= {maximum}")
    return normalized


def set_reals(
    settings: object,
    *names: str,
    minimum: float | None = None,
    maximum: float | None = None,
    strict_minimum: bool = False,
    optional: bool = False,
) -> None:
    """Replace the named fields of a frozen settings object by checked floats.

    ``optional`` accepts ``None``, which stays as it is.
    """
    for name in names:
        value = getattr(settings, name)
        if value is None and optional:
            continue
        checked = finite_real(
            f"{type(settings).__name__}.{name}",
            value,
            minimum=minimum,
            maximum=maximum,
            strict_minimum=strict_minimum,
        )
        object.__setattr__(settings, name, checked)


def check_counts(settings: object, *names: str, minimum: int) -> None:
    """Reject a named field that is not an integer of at least ``minimum``."""
    for name in names:
        value = getattr(settings, name)
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"{type(settings).__name__}.{name} must be an integer")
        if value < minimum:
            raise ValueError(f"{type(settings).__name__}.{name} must be >= {minimum}")


def check_booleans(settings: object, *names: str) -> None:
    """Reject a named field that is not a bool."""
    for name in names:
        if not isinstance(getattr(settings, name), bool):
            raise TypeError(f"{type(settings).__name__}.{name} must be a boolean")


def check_types(settings: object, expected: dict[str, type]) -> None:
    """Reject a field that is not an instance of its class in ``expected``."""
    for name, cls in expected.items():
        if not isinstance(getattr(settings, name), cls):
            raise TypeError(f"{type(settings).__name__}.{name} must be a {cls.__name__} instance")


def vector_or_field(name: str, value: Any) -> tuple[float, float, float] | np.ndarray:
    """Return a detached uniform ``(3,)`` vector or ``(n, 3)`` field."""
    array = np.asarray(value, dtype=np.float64)
    if array.shape != (3,) and (array.ndim != 2 or array.shape[1:] != (3,)):
        raise ValueError(f"{name} must have shape (3,) or (n, 3); got {array.shape}")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    if array.ndim == 1:
        return tuple(float(component) for component in array)
    copied = array.copy()
    copied.setflags(write=False)
    return copied


def check_schedule(name: str, schedule: object, *, optional: bool = False) -> None:
    """Reject anything other than a shared output schedule."""
    if schedule is None and optional:
        return
    if not isinstance(schedule, EverySteps | EveryTime | FinalOnly):
        allowed = "EverySteps, EveryTime, FinalOnly" + (" or None" if optional else "")
        raise TypeError(f"{name} must be {allowed}")


def choice(name: str, value: Any, choices: set[str] | frozenset[str]) -> None:
    """Reject a value that is not one of ``choices``."""
    if value not in choices:
        raise ValueError(f"{name} must be one of {sorted(choices)}; got {value!r}")
