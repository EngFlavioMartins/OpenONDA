"""Closed triangulated surfaces for the Cartesian mesher and their STL files."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import struct
from typing import Literal, TypeAlias

import numpy as np

from openonda.core.file_output import write_text_once

# x_min, x_max, y_min, y_max, z_min, z_max
SurfaceBounds: TypeAlias = tuple[float, float, float, float, float, float]

# Largest distance between the corners of two files of one surface, as a part of the largest
# coordinate: two units of the last digit that write_stl prints.
_SAME_SURFACE_TOLERANCE = 2e-9


def _ascii_triangles(data: bytes, path: Path) -> np.ndarray:
    """Return the triangle corners of an ASCII STL file, shape ``(n, 3, 3)``."""
    try:
        text = data.decode("ascii")
    except UnicodeDecodeError as exc:
        raise ValueError(f"Cannot decode STL surface as ASCII: {path}") from exc

    vertex_position: list[tuple[float, float, float]] = []
    for line in text.splitlines():
        fields = line.split()
        if fields and fields[0].lower() == "vertex":
            if len(fields) != 4:
                raise ValueError(f"Malformed STL vertex in {path}: {line.strip()}")
            try:
                vertex_position.append((float(fields[1]), float(fields[2]), float(fields[3])))
            except ValueError as exc:
                raise ValueError(f"Malformed STL vertex in {path}: {line.strip()}") from exc

    if not vertex_position or len(vertex_position) % 3:
        raise ValueError(f"STL surface contains no complete triangles: {path}")
    return np.asarray(vertex_position, dtype=np.float64).reshape(-1, 3, 3)


def _binary_triangles(data: bytes, count: int) -> np.ndarray:
    """Return the ``count`` triangles of a binary STL file, shape ``(n, 3, 3)``."""
    record = np.dtype(
        [
            ("normal", "<f4", (3,)),
            ("vertex_position", "<f4", (3, 3)),
            ("attribute", "<u2"),
        ]
    )
    facets = np.frombuffer(data, dtype=record, count=count, offset=84)
    return np.asarray(facets["vertex_position"], dtype=np.float64)


def _read_stl(path: Path) -> tuple[np.ndarray, bytes]:
    """Return the triangles of an STL file and the bytes of the file."""
    if path.suffix.lower() != ".stl":
        raise ValueError(f"surface_file must be an STL file, got: {path}")
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise FileNotFoundError(f"Cannot read STL surface: {path}") from exc

    binary_count = struct.unpack_from("<I", data, 80)[0] if len(data) >= 84 else -1
    binary_size = 84 + 50 * binary_count
    if binary_count >= 0 and binary_size == len(data):
        triangles = _binary_triangles(data, binary_count)
    else:
        triangles = _ascii_triangles(data, path)
    return np.ascontiguousarray(triangles), data


def _doubled_area_vectors(triangles: np.ndarray) -> np.ndarray:
    """Return the normal of each triangle with twice its area as length."""
    corner = triangles[:, 0]
    return np.cross(triangles[:, 1] - corner, triangles[:, 2] - corner)


def write_stl_text(path: str | Path, text: str) -> Path:
    """Write the text of an ASCII STL file, unless the file already holds its surface.

    The key of a stored mesh contains the bytes of its surface file, and the last digits of
    computed corners depend on the processor. A file whose corners agree with those of ``text``
    to round-off therefore stays as it is. MPI ranks share the file as in :func:`write_stl`.

    Parameters
    ----------
    path : str or pathlib.Path
        STL file.
    text : str
        Complete content of the file.

    Returns
    -------
    pathlib.Path
        The path of the file.
    """
    path = Path(path)
    corners = _ascii_triangles(text.encode("ascii"), path)
    tolerance = _SAME_SURFACE_TOLERANCE * np.abs(corners).max()

    def holds_surface(existing: str) -> bool:
        try:
            stored = _ascii_triangles(existing.encode("utf-8"), path)
        except ValueError:
            return False
        return stored.shape == corners.shape and bool(np.abs(stored - corners).max() <= tolerance)

    return write_text_once(path, text, is_equivalent=holds_surface)


def write_stl(path: str | Path, triangles: np.ndarray, name: str = "body", digits: int = 9) -> Path:
    """Write a triangulated surface as an ASCII STL file.

    Every MPI rank may call it: the first one writes the file, the others wait
    for it. A file that already holds the surface to round-off is left as it is.

    Parameters
    ----------
    path : str or pathlib.Path
        STL file.
    triangles : numpy.ndarray, shape (n, 3, 3)
        Corners in m of the triangles, counterclockwise seen from outside the body.
    name : str, default="body"
        Name of the solid in the file.
    digits : int, default=9
        Digits after the decimal point of the first digit.

    Returns
    -------
    pathlib.Path
        The path of the file.
    """
    triangles = np.asarray(triangles, dtype=np.float64)
    normals = _doubled_area_vectors(triangles)
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    normals /= np.where(lengths > 0.0, lengths, 1.0)

    def text(vector: np.ndarray) -> str:
        return " ".join(f"{value:.{digits}e}" for value in vector)

    lines = [f"solid {name}"]
    for normal, triangle in zip(normals, triangles, strict=True):
        lines += [f"  facet normal {text(normal)}", "    outer loop"]
        lines += [f"      vertex {text(corner)}" for corner in triangle]
        lines += ["    endloop", "  endfacet"]
    lines.append(f"endsolid {name}")
    return write_stl_text(path, "\n".join(lines) + "\n")


def write_moved_stl(
    source: str | Path,
    path: str | Path,
    *,
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    shift: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> Path:
    """Write a scaled and shifted copy of an ASCII STL file.

    The facet normals are copied, so the scale has to keep their directions, as a stretch
    of a cylinder along its axis does. MPI ranks share the file as in :func:`write_stl`.

    Parameters
    ----------
    source : str or pathlib.Path
        ASCII STL file to read.
    path : str or pathlib.Path
        STL file to write.
    scale : tuple of float
        Factor of each coordinate, applied before the shift.
    shift : tuple of float
        Distance in m added to each coordinate.

    Returns
    -------
    pathlib.Path
        The path of the written file.
    """
    lines = []
    for line in Path(source).read_text(encoding="ascii").splitlines():
        fields = line.split()
        if fields and fields[0] == "vertex":
            corner = (
                float(value) * factor + distance
                for value, factor, distance in zip(fields[1:], scale, shift, strict=True)
            )
            line = "      vertex " + " ".join(f"{value:.12e}" for value in corner)
        lines.append(line)
    return write_stl_text(path, "\n".join(lines) + "\n")


def _validate_triangles(triangles: np.ndarray, path: Path) -> None:
    """Check that the triangles are finite, not degenerate and enclose a volume."""
    if len(triangles) < 4:
        raise ValueError(f"STL surface must contain at least four triangles: {path}")
    if not np.all(np.isfinite(triangles)):
        raise ValueError(f"STL surface contains non-finite coordinates: {path}")

    doubled_areas = np.linalg.norm(_doubled_area_vectors(triangles), axis=1)
    extent = np.ptp(triangles, axis=(0, 1))
    scale = max(float(extent.max()), 1.0)
    if np.any(doubled_areas <= np.finfo(np.float64).eps * scale * scale * 32.0):
        raise ValueError(f"STL surface contains degenerate triangles: {path}")

    tolerance = scale * 1.0e-9
    quantized = np.rint(triangles.reshape(-1, 3) / tolerance).astype(np.int64)
    _, vertex_ids = np.unique(quantized, axis=0, return_inverse=True)
    triangle_ids = vertex_ids.reshape(-1, 3)
    edges = np.sort(triangle_ids[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    _, edge_counts = np.unique(edges, axis=0, return_counts=True)
    if np.any(edge_counts != 2):
        raise ValueError(f"STL surface is not watertight: {path}")
    if np.any(extent <= 0.0):
        raise ValueError(f"STL surface has zero extent: {path}")


def _is_axis_aligned_box(triangles: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> bool:
    """Whether the triangles cover exactly the six sides of their bounding box."""
    extent = upper - lower
    tolerance = max(float(extent.max()), 1.0) * 1.0e-8
    flat = np.all(np.abs(triangles - triangles[:, :1]) <= tolerance, axis=1)
    corner = triangles[:, 0]
    # Whether each triangle lies on the lower and on the upper side along each axis.
    on_side = np.stack([flat & (np.abs(corner - bound) <= tolerance) for bound in (lower, upper)])
    if not on_side.any(axis=(0, 2)).all() or not on_side.any(axis=1).all():
        return False
    area = 0.5 * np.linalg.norm(_doubled_area_vectors(triangles), axis=1).sum()
    box_area = 2.0 * (extent[0] * extent[1] + extent[1] * extent[2] + extent[0] * extent[2])
    return bool(np.isclose(area, box_area, rtol=1.0e-8, atol=tolerance**2))


@dataclass(frozen=True)
class TriangulatedSurface:
    """Closed surface of a body, read from an STL file.

    Attributes
    ----------
    path : pathlib.Path
        Absolute path of the file.
    triangles : numpy.ndarray, shape (n, 3, 3)
        Corners of the triangles in m, read-only.
    bounds : tuple of float
        Bounding box ``(x_min, x_max, y_min, y_max, z_min, z_max)`` in m.
    sha256 : str
        Digest of the file content.
    kind : {'box', 'general'}
        ``'box'`` for a box along the axes, whose edges the mesher keeps
        exactly, ``'general'`` for any other surface.
    """

    path: Path
    triangles: np.ndarray
    bounds: SurfaceBounds
    sha256: str
    kind: Literal["box", "general"]

    @classmethod
    def from_stl(cls, surface_file: str | Path) -> TriangulatedSurface:
        """Read and check a surface; it must be closed, with two triangles at every edge."""
        path = Path(surface_file).expanduser().resolve()
        triangles, data = _read_stl(path)
        _validate_triangles(triangles, path)
        lower, upper = triangles.min(axis=(0, 1)), triangles.max(axis=(0, 1))
        x, y, z = zip(lower.tolist(), upper.tolist(), strict=True)
        triangles.setflags(write=False)
        return cls(
            path=path,
            triangles=triangles,
            bounds=(*x, *y, *z),
            sha256=hashlib.sha256(data).hexdigest(),
            kind="box" if _is_axis_aligned_box(triangles, lower, upper) else "general",
        )


__all__ = [
    "SurfaceBounds",
    "TriangulatedSurface",
    "write_moved_stl",
    "write_stl",
    "write_stl_text",
]
