"""Shared files written once per run."""

from __future__ import annotations

import pytest

from openonda.core import file_output
from openonda.core.file_output import write_file_once, write_text_once


def test_writes_missing_file_and_parents(tmp_path):
    path = tmp_path / "geometry" / "body.stl"
    assert write_text_once(path, "solid a\n") == path
    assert path.read_text() == "solid a\n"


def test_replaces_different_text(tmp_path):
    path = tmp_path / "body.stl"
    path.write_text("old\n")
    write_text_once(path, "new\n")
    assert path.read_text() == "new\n"


def test_an_equivalent_text_is_kept(tmp_path):
    path = tmp_path / "body.stl"
    path.write_text("old\n")
    write_text_once(path, "new\n", is_equivalent=lambda existing: existing.startswith("old"))
    assert path.read_text() == "old\n"
    write_text_once(path, "new\n", is_equivalent=lambda existing: False)
    assert path.read_text() == "new\n"


def test_same_text_is_not_rewritten(tmp_path):
    path = tmp_path / "body.stl"
    write_text_once(path, "same\n")
    stamp = path.stat().st_mtime_ns
    write_text_once(path, "same\n")
    assert path.stat().st_mtime_ns == stamp


def test_a_file_is_written_only_when_it_is_missing(tmp_path):
    path = tmp_path / "geometry" / "body.stl"
    calls = []

    def write(temporary):
        calls.append(temporary.suffix)
        temporary.write_text("solid a\n")

    assert write_file_once(path, write) == path
    assert write_file_once(path, write) == path
    assert calls == [".stl"]
    assert path.read_text() == "solid a\n"


def test_other_ranks_wait_for_the_file_of_rank_0(tmp_path, monkeypatch):
    monkeypatch.setattr(file_output, "mpi_rank", lambda: 1)
    path = tmp_path / "body.stl"
    with pytest.raises(RuntimeError, match="not written by rank 0"):
        write_file_once(path, lambda temporary: temporary.touch(), timeout=0.1)
    assert not path.exists()
