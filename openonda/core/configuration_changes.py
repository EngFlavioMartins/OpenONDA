"""Settings that may differ between a backup and the case that continues from it.

A run continues only with the settings that wrote the backup. Each exception is named by its exact
path, such as ``induction.theta`` or ``domains[0].padding``.
"""

from collections.abc import Collection, Iterator, Mapping
from enum import Enum
import json
import re
from typing import Any


class _MissingConfigurationValue(Enum):
    MISSING = "missing configuration value"


#: Stands for a setting that one of the two configurations does not have.
MISSING_CONFIGURATION_VALUE = _MissingConfigurationValue.MISSING

_PATH = re.compile(r"[A-Za-z_]\w*(?:\[\d+\])*(?:\.[A-Za-z_]\w*(?:\[\d+\])*)*", re.ASCII)
_PART = re.compile(r"([A-Za-z_]\w*)|\[(\d+)\]", re.ASCII)


def _value_at(configuration: object, path: str) -> object:
    """Return the value at ``path``, or MISSING_CONFIGURATION_VALUE."""
    value = configuration
    for key, index in _PART.findall(path):
        if key:
            if not isinstance(value, dict) or key not in value:
                return MISSING_CONFIGURATION_VALUE
            value = value[key]
        else:
            if not isinstance(value, list) or int(index) >= len(value):
                return MISSING_CONFIGURATION_VALUE
            value = value[int(index)]
    return value


def _comparable(value: object) -> str | _MissingConfigurationValue:
    """Return the JSON text of a value, which tells ``True`` from ``1`` and refuses NaN."""
    if value is MISSING_CONFIGURATION_VALUE:
        return MISSING_CONFIGURATION_VALUE
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _record(value: object) -> dict[str, Any]:
    """Return a setting as an entry of the run metadata."""
    if value is MISSING_CONFIGURATION_VALUE:
        return {"present": False}
    return {"present": True, "value": json.loads(_comparable(value))}


def _changed_paths(current: object, stored: object, path: str = "") -> Iterator[str]:
    """Yield the paths at which two configurations differ."""
    if isinstance(current, dict) and isinstance(stored, dict):
        for key in current.keys() | stored.keys():
            child = f"{path}.{key}" if path else key
            if key in current and key in stored:
                yield from _changed_paths(current[key], stored[key], child)
            else:
                yield child
    elif isinstance(current, list) and isinstance(stored, list) and len(current) == len(stored):
        for index, (new, old) in enumerate(zip(current, stored, strict=True)):
            yield from _changed_paths(new, old, f"{path}[{index}]")
    elif _comparable(current) != _comparable(stored):
        yield path


def _checked_paths(paths: Collection[str]) -> set[str]:
    """Return the allowed paths as a set after a check of their form."""
    if isinstance(paths, str | bytes) or not isinstance(paths, Collection):
        raise TypeError("allowed_config_differences must be a collection of exact paths")
    if any(not isinstance(path, str) or not _PATH.fullmatch(path) for path in paths):
        raise ValueError("allowed_config_differences requires exact dotted paths without wildcards")
    if len(set(paths)) != len(paths):
        raise ValueError("allowed_config_differences names a path twice")
    return set(paths)


def _checked_expectations(
    expected: Mapping[str, tuple[object, object]] | None, allowed: set[str]
) -> dict[str, tuple[object, object]]:
    """Return the comparable ``(stored, current)`` pair of every path with an expectation."""
    if expected is None:
        return {}
    if not isinstance(expected, Mapping):
        raise TypeError("expected_config_differences must map paths to (stored, current) values")
    if expected.keys() - allowed:
        raise ValueError("expected_config_differences may only name allowed paths")
    pairs = {}
    for path, values in expected.items():
        if not isinstance(values, tuple | list) or len(values) != 2:
            raise ValueError(f"the expectation of {path!r} must be a pair (stored, current)")
        pairs[path] = (_comparable(values[0]), _comparable(values[1]))
    return pairs


def check_configuration_changes(
    current: dict[str, Any],
    stored: dict[str, Any],
    *,
    allowed_config_differences: Collection[str] = (),
    expected_config_differences: Mapping[str, tuple[object, object]] | None = None,
    ignored: Collection[str] = (),
) -> tuple[dict[str, Any], ...]:
    """Raise unless two configurations differ in the allowed settings only.

    Parameters
    ----------
    current, stored : dict[str, Any]
        Settings of the case and of the backup, as JSON values.
    allowed_config_differences : collection of str, default=()
        Exact paths that may differ. Every one of them has to differ.
    expected_config_differences : mapping or None, default=None
        ``(stored, current)`` values that an allowed path must have. Required where a whole group
        of settings changes or is missing on one side, which
        :data:`MISSING_CONFIGURATION_VALUE` marks.
    ignored : collection of str, default=()
        Paths whose difference needs no permission.

    Returns
    -------
    tuple[dict[str, Any], ...]
        Path, stored and current value of every allowed difference, for the run metadata.
    """
    allowed = _checked_paths(allowed_config_differences)
    expectations = _checked_expectations(expected_config_differences, allowed)
    changed = set(_changed_paths(current, stored)) - set(ignored)
    if allowed - changed:
        raise ValueError(
            "allowed settings that do not differ: " + ", ".join(sorted(allowed - changed))
        )
    if changed - allowed:
        raise ValueError(
            "numerical configuration mismatch at " + ", ".join(sorted(changed - allowed))
        )

    changes = []
    for path in sorted(allowed):
        old, new = _value_at(stored, path), _value_at(current, path)
        if path in expectations:
            if expectations[path] != (_comparable(old), _comparable(new)):
                raise ValueError(f"the values at {path} are not the expected ones")
        elif any(
            value is MISSING_CONFIGURATION_VALUE or isinstance(value, dict | list)
            for value in (old, new)
        ):
            raise ValueError(
                f"{path!r} is a group of settings or missing on one side: "
                "expected_config_differences must give its stored and current values"
            )
        changes.append({"path": path, "stored": _record(old), "current": _record(new)})
    return tuple(changes)


__all__ = ["MISSING_CONFIGURATION_VALUE", "check_configuration_changes"]
