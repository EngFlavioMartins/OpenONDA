"""Numba decorator that works without the compilation cache on disk."""

from __future__ import annotations

from collections.abc import Callable
import logging
from typing import Any, TypeVar

from numba import njit as _numba_njit

_Function = TypeVar("_Function", bound=Callable[..., Any])
_LOGGER = logging.getLogger("openonda")
_uncached_warning_logged = False


def _compile_uncached(error: RuntimeError) -> None:
    """Re-raise ``error`` unless it is Numba's missing-cache error; warn once."""
    global _uncached_warning_logged
    if "no locator available" not in str(error):
        raise error
    if not _uncached_warning_logged:
        _LOGGER.warning(
            "The Numba cache directory is not writable, so every start recompiles the "
            "Numba kernels; set NUMBA_CACHE_DIR to a writable directory"
        )
        _uncached_warning_logged = True


def cacheable_njit(*args: Any, **kwargs: Any) -> Any:
    """Return a Numba decorator that compiles without the disk cache when it is unavailable.

    Parameters
    ----------
    *args, **kwargs : object
        Arguments accepted by :func:`numba.njit`. ``cache=True`` remains the
        normal path.

    Returns
    -------
    callable
        Numba dispatcher or decorator, matching :func:`numba.njit`.

    Notes
    -----
    Numba raises an error at the import of a kernel with ``cache=True`` if neither the
    package folder nor the user cache can be written. Such a kernel is compiled without the
    cache, and the first one logs a warning. All other errors are raised as they are.
    """
    if not kwargs.get("cache"):
        return _numba_njit(*args, **kwargs)

    uncached = dict(kwargs)
    uncached["cache"] = False

    if args and callable(args[0]):
        try:
            return _numba_njit(*args, **kwargs)
        except RuntimeError as error:
            _compile_uncached(error)
            return _numba_njit(*args, **uncached)

    configured = _numba_njit(*args, **kwargs)

    def decorate(function: _Function) -> Any:
        try:
            return configured(function)
        except RuntimeError as error:
            _compile_uncached(error)
            return _numba_njit(*args, **uncached)(function)

    return decorate
