"""Shared text files written once per run."""

from __future__ import annotations

from openonda.core.file_output import write_text_once


def test_writes_missing_file_and_parents(tmp_path):
    path = tmp_path / "geometry" / "body.stl"
    assert write_text_once(path, "solid a\n") == path
    assert path.read_text() == "solid a\n"


def test_replaces_different_text(tmp_path):
    path = tmp_path / "body.stl"
    path.write_text("old\n")
    write_text_once(path, "new\n")
    assert path.read_text() == "new\n"


def test_keep_existing_leaves_file(tmp_path):
    path = tmp_path / "body.stl"
    path.write_text("old\n")
    write_text_once(path, "new\n", keep_existing=True)
    assert path.read_text() == "old\n"


def test_same_text_is_not_rewritten(tmp_path):
    path = tmp_path / "body.stl"
    write_text_once(path, "same\n")
    stamp = path.stat().st_mtime_ns
    write_text_once(path, "same\n")
    assert path.stat().st_mtime_ns == stamp
