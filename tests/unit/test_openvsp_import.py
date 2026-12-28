"""Lifting surfaces read from OpenVSP DegenGeom files."""

import numpy as np
import pytest

from openonda.vpm.vlm.openvsp import load_degengeom_csv

CHORD_STATIONS = 4
SPAN_STATIONS = 3


def _swept_wing():
    """Return the points of a swept tapered plate, chord stations along the first axis."""
    fraction, y = np.meshgrid(
        np.linspace(0.0, 1.0, CHORD_STATIONS), np.linspace(0.0, 2.0, SPAN_STATIONS), indexing="ij"
    )
    x = 0.25 * y + fraction * (1.0 - 0.2 * y)
    return np.stack((x, y, 0.1 * y), axis=-1)


def _plate_file(path, points, *, component="LIFTING_SURFACE,Main Wing,0"):
    """Write a plate section: the cross sections one after the other along the span."""
    rows = [
        ",".join(f"{value:.17g}" for value in point)
        for point in np.swapaxes(points, 0, 1).reshape(-1, 3)
    ]
    n_chord, n_span = points.shape[:2]
    lines = [component, f"PLATE,{n_span},{n_chord}", "# x,y,z", *rows]
    path.write_text("\n".join(lines) + "\n")
    return path


def test_plate_section_becomes_one_segment_per_spanwise_cell(tmp_path):
    points = _swept_wing()
    aircraft = load_degengeom_csv(_plate_file(tmp_path / "wing.csv", points))
    (wing,) = aircraft.wings.values()
    assert wing.uid == "Main_Wing_0"
    assert aircraft.total_n_panels() == (CHORD_STATIONS - 1) * (SPAN_STATIONS - 1)
    for station, segment in enumerate(wing.segments.values()):
        corners = {
            "a": points[0, station],
            "b": points[0, station + 1],
            "c": points[-1, station + 1],
            "d": points[-1, station],
        }
        for name, corner in corners.items():
            np.testing.assert_array_equal(segment.vertex_position[name], corner)


def test_labelled_points_are_read_in_any_order(tmp_path):
    points = _swept_wing()
    n_chord, n_span = points.shape[:2]
    rows = [
        f"{points[i, j, 0]:.17g},{points[i, j, 1]:.17g},{points[i, j, 2]:.17g},{i / 3},{j / 2}"
        for i in range(n_chord)
        for j in range(n_span)
    ]
    shuffled = [rows[index] for index in np.random.default_rng(3).permutation(len(rows))]
    path = tmp_path / "labelled.csv"
    path.write_text("\n".join(["COMPONENT,blade,rotor", "SURFACE", "x,y,z,u,w", *shuffled]))
    labelled = load_degengeom_csv(path)
    ordered = load_degengeom_csv(_plate_file(tmp_path / "wing.csv", points))
    assert labelled.refs["area"] == ordered.refs["area"]
    np.testing.assert_array_equal(labelled.refs["geometry_centre"], ordered.refs["geometry_centre"])

    path.write_text("\n".join(["SURFACE", "x,y,z,u,w", *shuffled[1:]]))
    with pytest.raises(ValueError, match="incomplete U/W point grid"):
        load_degengeom_csv(path)


def test_files_without_a_usable_surface_are_refused(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_degengeom_csv(tmp_path / "missing.csv")

    path = tmp_path / "wing.csv"
    path.write_text(
        "LIFTING_SURFACE,wing,0\nSURFACE_NODE,2,2\n# x,y,z\n0,0,0\n1,0,0\n0,1,0\n1,1,0\n"
    )
    with pytest.raises(ValueError, match="No lifting-surface point tables"):
        load_degengeom_csv(path)

    points = _swept_wing()
    points[:, 1] = points[:, 0]
    with pytest.raises(ValueError, match="degenerate segment"):
        load_degengeom_csv(_plate_file(path, points))

    text = _plate_file(path, _swept_wing()).read_text()
    path.write_text(text.rsplit("\n", 2)[0])
    with pytest.raises(ValueError, match="declares 12 points"):
        load_degengeom_csv(path)
