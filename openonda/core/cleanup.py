"""Cleanup helpers that keep the first failure of an operation."""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any


@contextmanager
def on_failure(action: Callable[[BaseException], Any]) -> Iterator[None]:
    """Call ``action(error)`` when the block raises, then re-raise the error.

    Parameters
    ----------
    action : Callable[[BaseException], Any]
        Cleanup that receives the error raised in the block.
    """
    try:
        yield
    except BaseException as error:
        action(error)
        raise


class FailureCollector:
    """Run cleanup steps in order and keep the first failure.

    Parameters
    ----------
    failure : BaseException or None
        Failure already raised before the cleanup starts.
    """

    def __init__(self, failure: BaseException | None = None) -> None:
        self.failure = failure

    def run(self, action: Callable[..., Any], *args: Any, **kwargs: Any) -> BaseException | None:
        """Call ``action`` and return its failure instead of raising it.

        Parameters
        ----------
        action : Callable
            Cleanup step.
        *args, **kwargs
            Arguments of the step.

        Returns
        -------
        BaseException or None
            The failure of this step, or None when it succeeded.
        """
        try:
            action(*args, **kwargs)
        except BaseException as error:
            if self.failure is None:
                self.failure = error
            return error
        return None

    def raise_first(self) -> None:
        """Raise the first recorded failure, if any."""
        if self.failure is not None:
            raise self.failure


def note_cleanup_failure(
    error: BaseException, action: Callable[[], Any], label: str
) -> BaseException | None:
    """Run ``action`` while ``error`` unwinds and attach any cleanup failure as a note.

    Parameters
    ----------
    error : BaseException
        Failure being propagated.
    action : Callable[[], Any]
        Cleanup step.
    label : str
        Name of the cleanup in the note.

    Returns
    -------
    BaseException or None
        The cleanup failure, or None when the cleanup succeeded.
    """
    cleanup_failure = FailureCollector().run(action)
    if cleanup_failure is not None:
        error.add_note(f"{label} also failed: {cleanup_failure!r}")
    return cleanup_failure
