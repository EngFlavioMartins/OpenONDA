"""Tests of the cleanup helpers."""

import pytest

from openonda.core.cleanup import FailureCollector, note_cleanup_failure, on_failure


def test_on_failure_calls_action_and_reraises():
    seen = []
    with pytest.raises(ValueError, match="step"), on_failure(seen.append):
        raise ValueError("step")
    assert isinstance(seen[0], ValueError)


def test_on_failure_skips_action_on_success():
    seen = []
    with on_failure(seen.append):
        pass
    assert seen == []


def test_on_failure_lets_action_replace_error():
    def wrap(error):
        raise RuntimeError("wrapped") from error

    with pytest.raises(RuntimeError, match="wrapped") as info, on_failure(wrap):
        raise ValueError("step")
    assert isinstance(info.value.__cause__, ValueError)


def test_failure_collector_keeps_first_failure():
    calls = []
    cleanup = FailureCollector()
    first = cleanup.run(lambda: (_ for _ in ()).throw(KeyError("a")))
    second = cleanup.run(lambda: (_ for _ in ()).throw(OSError("b")))
    assert cleanup.run(calls.append, 1) is None
    assert calls == [1]
    assert cleanup.failure is first and isinstance(second, OSError)
    with pytest.raises(KeyError):
        cleanup.raise_first()


def test_note_cleanup_failure_adds_note():
    error = ValueError("step")

    def fail():
        raise OSError("close")

    cleanup_failure = note_cleanup_failure(error, fail, "Field cleanup")
    assert isinstance(cleanup_failure, OSError)
    assert error.__notes__ == ["Field cleanup also failed: OSError('close')"]
    assert note_cleanup_failure(error, lambda: None, "Other") is None
