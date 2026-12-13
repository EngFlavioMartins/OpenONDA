"""Wall surfaces of a moving mesh at the pose of each visualization frame.

A frame of a moving mesh shows the cells at their current place, but a body is easier to follow as
its own surface. :class:`WallSurfaceWriter` writes the faces of every wall patch as PolyData
(``solution/walls/walls_<step>.vtp``), listed with their times in ``solution/walls.pvd``. A file
holds only the wall polygons and a ``patch_id`` per face (the patch names are in the field data), so
it stays small next to the volume frames.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from openonda.core.solution_layout import collection_path, component_directory
from openonda.core.vtk_output import add_frame, write_vtk_dataset


def wall_patches(mesh_data: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the wall patches of ``mesh_data`` in their stored order."""
    return [patch for patch in mesh_data["boundary"] if patch.get("type") == "wall"]


def _local_wall_faces(mesh_data: dict[str, Any], names: list[str]):
    """Return the wall faces of the cells this rank owns.

    Returns the face vertex lists and the index in ``names`` of each face's patch. A partitioned
    mesh also holds the faces of its halo cells, which another rank owns, so only the faces whose
    owner cell is one of the owned cells are kept.
    """
    faces = mesh_data["faces"]
    owners = np.asarray(mesh_data["owners"])
    n_owned = int(mesh_data.get("_n_owned", mesh_data["n_cells"]))
    selected, patch_ids = [], []
    for patch in wall_patches(mesh_data):
        first = int(patch["start_face"])
        face_ids = np.arange(first, first + int(patch["n_faces"]))
        face_ids = face_ids[owners[face_ids] < n_owned]
        selected.extend(faces[index] for index in face_ids)
        patch_ids.append(np.full(len(face_ids), names.index(str(patch["name"])), dtype=np.int32))
    patch_ids = np.concatenate(patch_ids) if patch_ids else np.zeros(0, dtype=np.int32)
    return selected, patch_ids


class WallSurfaceWriter:
    """Write the wall patches of a mesh at its current vertex positions.

    The face topology is taken once; each :meth:`write` reads the current
    ``mesh_data["vertex_position"]``, so a rigidly moving mesh is written where it is. Under MPI the
    call is collective over ``comm``: every rank sends its owned wall faces to the root, which
    writes one file.

    Parameters
    ----------
    mesh_data : dict
        The solver's (local) mesh; its vertex positions are read at every write.
    solution_directory : str or pathlib.Path
        Case-local solution root.
    comm : mpi4py.MPI.Comm, optional
        An ``mpi4py`` communicator of a partitioned mesh; construction is then collective too.
    """

    def __init__(
        self,
        mesh_data: dict[str, Any],
        solution_directory: str | Path,
        *,
        comm: Any = None,
    ) -> None:
        self.mesh_data = mesh_data
        self.comm = comm
        self.is_root = comm is None or comm.Get_rank() == 0
        self.directory = component_directory(solution_directory, "walls")
        self.collection = collection_path(solution_directory, "walls")
        names = [str(patch["name"]) for patch in wall_patches(mesh_data)]
        if comm is not None:
            # A rank without a wall face holds no wall patch: number the patches of all ranks alike.
            names = [name for rank_names in comm.allgather(names) for name in rank_names]
        self.patch_names = list(dict.fromkeys(names))
        faces, self.patch_ids = _local_wall_faces(mesh_data, self.patch_names)
        used = np.unique(np.concatenate(faces)) if faces else np.zeros(0, dtype=np.int64)
        lookup = np.full(len(mesh_data["vertex_position"]), -1, dtype=np.int64)
        lookup[used] = np.arange(len(used))
        self.vertices = used
        self.offsets = np.concatenate(([0], np.cumsum([len(face) for face in faces]))).astype(
            np.int64
        )
        self.connectivity = lookup[np.concatenate(faces)] if faces else np.zeros(0, dtype=np.int64)

    @property
    def enabled(self) -> bool:
        """Whether the mesh has a wall patch anywhere."""
        return bool(self.patch_names)

    def write(self, step: int, time: float) -> Path | None:
        """Write the walls at the current pose as frame ``step`` at ``time``.

        Returns the file written on the root rank, ``None`` on the other ranks.
        """
        points = np.asarray(self.mesh_data["vertex_position"], dtype=np.float64)[self.vertices]
        piece = (points, self.offsets, self.connectivity, self.patch_ids)
        pieces = [piece] if self.comm is None else self.comm.gather(piece, root=0)
        if not self.is_root:
            return None
        filename = self.directory / f"walls_{int(step):06d}.vtp"
        self.directory.mkdir(parents=True, exist_ok=True)
        write_vtk_dataset(_polydata(pieces, self.patch_names, time), filename)
        add_frame(self.collection, time, filename)
        return filename


def _polydata(pieces, patch_names: list[str], time: float):
    """Join the per-rank wall pieces into one ``vtkPolyData``."""
    import vtk
    from vtk.util.numpy_support import numpy_to_vtk, numpy_to_vtkIdTypeArray

    point_blocks, offset_blocks, connectivity_blocks, patch_blocks = [], [], [], []
    n_points = n_corners = 0
    for points, offsets, connectivity, patch_ids in pieces:
        point_blocks.append(points)
        offset_blocks.append(offsets[1:] + n_corners)
        connectivity_blocks.append(connectivity + n_points)
        patch_blocks.append(patch_ids)
        n_points += len(points)
        n_corners += int(offsets[-1])
    points = np.ascontiguousarray(np.concatenate(point_blocks).reshape(-1, 3))
    offsets = np.concatenate([[0], *offset_blocks]).astype(np.int64)
    connectivity = np.concatenate(connectivity_blocks).astype(np.int64)
    patch_ids = np.ascontiguousarray(np.concatenate(patch_blocks), dtype=np.int32)

    vtk_points = vtk.vtkPoints()
    vtk_points.SetData(numpy_to_vtk(points, deep=True))
    cells = vtk.vtkCellArray()
    cells.SetData(
        numpy_to_vtkIdTypeArray(offsets, deep=True),
        numpy_to_vtkIdTypeArray(connectivity, deep=True),
    )
    surface = vtk.vtkPolyData()
    surface.SetPoints(vtk_points)
    surface.SetPolys(cells)
    patch_array = numpy_to_vtk(patch_ids, deep=True)
    patch_array.SetName("patch_id")
    surface.GetCellData().AddArray(patch_array)
    time_array = vtk.vtkDoubleArray()
    time_array.SetName("TimeValue")
    time_array.InsertNextValue(float(time))
    surface.GetFieldData().AddArray(time_array)
    names = vtk.vtkStringArray()
    names.SetName("patch_names")
    for name in patch_names:
        names.InsertNextValue(name)
    surface.GetFieldData().AddArray(names)
    return surface
