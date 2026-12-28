"""Storage of an FVM mesh in one ``.npz`` file and the digest that identifies it."""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from openonda.core.file_output import write_npz_atomic

from ..mesh.topology import pack_face_nodes

FORMAT_VERSION = 2

# Entries of the file that are not arrays of the mesh.
_RESERVED = ("metadata", "face_vertices", "face_offsets")


def _json_value(value: object) -> Any:
    """Return a value of the mesh that is no array as JSON scalars, lists and mappings."""
    if isinstance(value, np.generic | np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_json_value(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if value is None or isinstance(value, str | int | float | bool):
        return value
    raise TypeError(f"Mesh metadata contains unsupported {type(value).__name__}")


def save_native_mesh(mesh_data: Mapping[str, Any], path: str | Path) -> Path:
    """Write a mesh into one compressed file, which appears only when it is complete.

    Entries whose name starts with an underscore belong to a running solver
    and are left out.

    Raises
    ------
    ValueError
        If ``path`` does not end in ``.npz``.
    TypeError
        If an entry can be stored neither as an array nor as JSON.
    """
    path = Path(path)
    if path.suffix.lower() != ".npz":
        raise ValueError("An FVM mesh file must use the extension '.npz'")
    faces = mesh_data["faces"]
    nodes, offsets = pack_face_nodes(faces, np.int32)
    arrays = {"face_vertices": nodes, "face_offsets": offsets}
    metadata: dict[str, Any] = {
        "format_version": FORMAT_VERSION,
        "faces_fixed_width": isinstance(faces, np.ndarray) and faces.ndim == 2,
    }
    for name, value in mesh_data.items():
        if name == "faces" or name.startswith("_"):
            continue
        if not isinstance(value, np.ndarray):
            metadata[name] = _json_value(value)
        elif value.dtype.hasobject:
            raise TypeError(f"Mesh array {name!r} cannot use object dtype")
        else:
            arrays[name] = np.ascontiguousarray(value)
    arrays["metadata"] = np.asarray(json.dumps(metadata, sort_keys=True, allow_nan=False))
    return write_npz_atomic(path, arrays)


def _unpacked_faces(
    nodes: np.ndarray, offsets: np.ndarray, fixed_width: bool
) -> np.ndarray | list[np.ndarray]:
    """Return the vertices of each face, as a table when ``fixed_width``."""
    if offsets.ndim != 1 or not len(offsets) or offsets[0] != 0 or offsets[-1] != len(nodes):
        raise ValueError("The face offsets of the FVM mesh file are invalid")
    widths = np.diff(offsets)
    if np.any(widths < 3):
        raise ValueError("The FVM mesh file holds a face with fewer than three vertices")
    if fixed_width:
        width = int(widths[0]) if len(widths) else 0
        if np.any(widths != width):
            raise ValueError("The faces of the FVM mesh file have different numbers of vertices")
        return nodes.reshape(len(widths), width)
    return [nodes[start:stop].copy() for start, stop in zip(offsets[:-1], offsets[1:], strict=True)]


def load_native_mesh(path: str | Path) -> dict[str, Any]:
    """Read a mesh written by :func:`save_native_mesh`.

    Raises
    ------
    ValueError
        If the file is no FVM mesh of the current format.
    """
    with np.load(Path(path), allow_pickle=False) as archive:
        missing = set(_RESERVED) - set(archive.files)
        if missing:
            raise ValueError(f"{path} is no FVM mesh file; missing entries: {sorted(missing)}")
        metadata = json.loads(str(archive["metadata"]))
        if not isinstance(metadata, dict):
            raise ValueError(f"The metadata of the FVM mesh file {path} are invalid")
        version = metadata.pop("format_version", None)
        if version != FORMAT_VERSION:
            raise ValueError(
                f"Unsupported FVM mesh file version {version}; expected {FORMAT_VERSION}"
            )
        faces = _unpacked_faces(
            np.asarray(archive["face_vertices"], dtype=np.int32),
            np.asarray(archive["face_offsets"], dtype=np.int64),
            bool(metadata.pop("faces_fixed_width", False)),
        )
        arrays = {name: archive[name] for name in archive.files if name not in _RESERVED}
    return {**arrays, **metadata, "faces": faces}


def _update_digest(digest: hashlib._Hash, value: object) -> None:
    """Add a value with its type to a digest; mappings are read in the order of their keys."""
    if isinstance(value, np.ndarray):
        array = np.ascontiguousarray(value)
        digest.update(b"array")
        digest.update(str(array.dtype).encode())
        digest.update(json.dumps(array.shape).encode())
        digest.update(array.tobytes())
    elif isinstance(value, dict):
        digest.update(b"dict")
        for key in sorted(value, key=str):
            _update_digest(digest, str(key))
            _update_digest(digest, value[key])
    elif isinstance(value, list | tuple):
        digest.update(b"sequence")
        for item in value:
            _update_digest(digest, item)
    elif isinstance(value, np.generic):
        _update_digest(digest, value.item())
    else:
        digest.update(type(value).__name__.encode())
        digest.update(repr(value).encode())


def mesh_digest(mesh_data: Mapping[str, Any]) -> str:
    """Return the SHA-256 digest of the faces, cells, vertices and patches of a mesh.

    A moving mesh is identified by the vertex positions it was built with. The
    digest does not depend on whether the faces are held as a table or a list.
    """
    nodes, offsets = pack_face_nodes(mesh_data["faces"], np.int32)
    digest = hashlib.sha256()
    _update_digest(
        digest,
        {
            "vertex_position": mesh_data.get(
                "reference_vertex_position", mesh_data["vertex_position"]
            ),
            "face_vertices": nodes,
            "face_offsets": offsets,
            "boundary": [
                {
                    "name": patch["name"],
                    "start_face": patch["start_face"],
                    "n_faces": patch["n_faces"],
                    "type": patch.get("type"),
                }
                for patch in mesh_data["boundary"]
            ],
            **{
                name: mesh_data[name]
                for name in ("owners", "neighbours", "n_cells", "n_faces", "n_interior_faces")
            },
        },
    )
    return digest.hexdigest()
