"""Building, loading and storing the mesh of an FVM case."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from ..io.mesh_storage import load_native_mesh, save_native_mesh
from ..io.vtk_exporter import VTKExporter, mesh_cell_fields
from .geometry import compute_mesh_geometry
from .progress import mesh_event, mesh_stage

if TYPE_CHECKING:
    from ..config.case import Output
    from .data import MeshData


def load_mesh_file(path: str | Path) -> MeshData:
    """Return the mesh of an ``.npz`` file written by :func:`save_mesh`."""
    path = Path(path)
    if path.suffix.lower() != ".npz":
        raise ValueError(f"Unsupported mesh file {path.name!r}; expected an OpenONDA '.npz' file")
    return load_native_mesh(path)


def build_or_load_mesh(source: object, *, cache_path: Path) -> tuple[MeshData, bool]:
    """Return the mesh of a case and whether it is already stored at ``cache_path``.

    Parameters
    ----------
    source : str, pathlib.Path, MeshData, mesher or callable
        Mesh file, mesh, mesher with a ``build()`` method or function. A function
        returns a mesh, a mesher or a mesh followed by other results.
    cache_path : pathlib.Path
        File of the case mesh. A Cartesian mesher reuses it when its input is
        the same.

    Raises
    ------
    TypeError
        If ``source`` gives no mesh.
    """
    if isinstance(source, str | Path):
        path = Path(source).resolve()
        mesh_event("mesh source", kind="file", path=path)
        return load_mesh_file(source), path == Path(cache_path).resolve()

    # The meshers load VTK, which a run from a mesh file does without.
    from .cache import build_or_load_cached_mesh, can_reuse_mesh

    mesh_event("mesh source", kind=type(source).__name__)
    if can_reuse_mesh(source):
        return build_or_load_cached_mesh(source, cache_path)
    generated = source() if callable(source) else source
    if callable(build := getattr(generated, "build", None)):
        generated = build()
    if isinstance(generated, tuple):
        generated = generated[0]
    if not isinstance(generated, dict):
        raise TypeError(
            "FVMCase.mesh must be a path, mesh mapping, mesher or callable returning one"
        )
    return generated, False


def save_mesh(mesh_data: MeshData, path: Path, output: Output) -> None:
    """Write a mesh and a ``.vtu`` file beside it that ParaView shows.

    Both are written before the geometry is computed, so that a mesh the solver
    rejects can be inspected; the cell volumes are added afterwards.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    view = path.with_suffix(".vtu")
    with mesh_stage("mesh export") as stage:
        exporter = VTKExporter(mesh_data, output)
        save_native_mesh(mesh_data, path)
        exporter.export(str(view), mesh_cell_fields(mesh_data))
        stage.details(native=path, visualisation=view)
    with mesh_stage("mesh geometry and final visualisation") as stage:
        volume = compute_mesh_geometry(mesh_data)["cell_volume"]
        exporter.export(str(view), mesh_cell_fields(mesh_data, volume))
        stage.details(cells=mesh_data["n_cells"], faces=mesh_data["n_faces"])
