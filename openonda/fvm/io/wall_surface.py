"""Wall surfaces of a moving mesh at the place they have in each visualization frame.

A body is easier to follow as its own surface than as the cells around it.
Each frame of a moving mesh therefore gets a file ``solution/walls/walls_<step>.vtp``
with the faces of all wall patches, listed with its time in ``solution/walls.pvd``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import vtk
from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray

from openonda.core.solution_layout import collection_path, component_directory
from openonda.core.vtk_output import add_frame, write_vtk_dataset

from ..mesh.topology import pack_face_nodes


def _wall_patches(mesh_data: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the wall patches of a mesh in their stored order."""
    return [patch for patch in mesh_data["boundary"] if patch.get("type") == "wall"]


def _owned_wall_faces(mesh_data: dict[str, Any], names: list[str]) -> tuple[list, np.ndarray]:
    """Return the vertices of the wall faces of this rank and the index in ``names`` of each.

    The local mesh of a partitioned run also holds wall faces of halo cells,
    which the rank that owns the cell writes.
    """
    n_owned = mesh_data.get("_n_owned", mesh_data["n_cells"])
    faces, patch_ids = [], [np.zeros(0, dtype=np.int32)]
    for patch in _wall_patches(mesh_data):
        patch_faces = np.arange(patch["n_faces"]) + patch["start_face"]
        patch_faces = patch_faces[mesh_data["owners"][patch_faces] < n_owned]
        faces.extend(mesh_data["faces"][face] for face in patch_faces)
        patch_ids.append(np.full(len(patch_faces), names.index(patch["name"]), dtype=np.int32))
    return faces, np.concatenate(patch_ids)


class WallSurfaceWriter:
    """Write the wall patches of a mesh where its vertices are.

    Parameters
    ----------
    mesh_data : dict
        Mesh of the solver on this rank; each file takes its current vertex positions.
    solution_directory : str or pathlib.Path
        Solution folder of the case.
    comm : mpi4py.MPI.Comm, optional
        Communicator of a partitioned mesh. Construction and :meth:`write` are
        then collective, and rank 0 writes the faces of all ranks.

    Attributes
    ----------
    patch_names : list[str]
        Wall patches of the whole mesh; the cell field ``patch_id`` indexes them.
    """

    def __init__(
        self, mesh_data: dict[str, Any], solution_directory: str | Path, *, comm: Any = None
    ) -> None:
        self._mesh_data = mesh_data
        self._comm = comm
        self._directory = component_directory(solution_directory, "walls")
        self._collection = collection_path(solution_directory, "walls")
        names = [patch["name"] for patch in _wall_patches(mesh_data)]
        if comm is not None:
            # A rank without a wall face does not know the patch.
            names = [name for rank_names in comm.allgather(names) for name in rank_names]
        self.patch_names = list(dict.fromkeys(names))
        faces, self._patch_ids = _owned_wall_faces(mesh_data, self.patch_names)
        nodes, self._offsets = pack_face_nodes(faces)
        self._vertices, self._connectivity = np.unique(nodes, return_inverse=True)

    def write(self, step: int, time: float) -> Path | None:
        """Write the walls of the frame ``step`` at ``time`` in s.

        Returns
        -------
        pathlib.Path or None
            The file on rank 0, ``None`` on the other ranks.
        """
        points = self._mesh_data["vertex_position"][self._vertices]
        piece = (points, self._offsets, self._connectivity, self._patch_ids)
        pieces = [piece] if self._comm is None else self._comm.gather(piece, root=0)
        if pieces is None:
            return None
        filename = self._directory / f"walls_{step:06d}.vtp"
        self._directory.mkdir(parents=True, exist_ok=True)
        write_vtk_dataset(_polydata(pieces, self.patch_names, time), filename)
        add_frame(self._collection, time, filename)
        return filename


def _polydata(
    pieces: list[tuple[np.ndarray, ...]], patch_names: list[str], time: float
) -> vtk.vtkPolyData:
    """Join the points, offsets, connectivity and patch numbers of all ranks into one surface."""
    points, offsets, connectivity, patch_ids = zip(*pieces, strict=True)
    first_point = np.cumsum([0, *map(len, points)])
    first_corner = np.cumsum([0, *map(len, connectivity)])
    all_offsets = [np.zeros(1, dtype=np.int64)]
    all_offsets += [part[1:] + first for part, first in zip(offsets, first_corner, strict=False)]
    all_corners = [part + first for part, first in zip(connectivity, first_point, strict=False)]

    vtk_points = vtk.vtkPoints()
    vtk_points.SetData(numpy_to_vtk(np.concatenate(points), deep=True))
    cells = vtk.vtkCellArray()
    cells.SetData(
        numpy_to_vtkIdTypeArray(np.concatenate(all_offsets), deep=True),
        numpy_to_vtkIdTypeArray(np.concatenate(all_corners), deep=True),
    )
    surface = vtk.vtkPolyData()
    surface.SetPoints(vtk_points)
    surface.SetPolys(cells)
    patch_array = numpy_to_vtk(np.concatenate(patch_ids), deep=True)
    patch_array.SetName("patch_id")
    surface.GetCellData().AddArray(patch_array)
    time_array = numpy_to_vtk(np.array([time], dtype=np.float64), deep=True)
    time_array.SetName("TimeValue")
    surface.GetFieldData().AddArray(time_array)
    name_array = vtk.vtkStringArray()
    name_array.SetName("patch_names")
    for name in patch_names:
        name_array.InsertNextValue(name)
    surface.GetFieldData().AddArray(name_array)
    return surface
