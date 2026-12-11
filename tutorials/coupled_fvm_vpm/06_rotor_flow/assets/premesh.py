"""Build and store the FVM mesh of a case before its run, as the solver does on rank 0.

The mesh is stored as ``assets/<mesh name>_mesh.npz`` with its meshing input hash, so the run
finds it ("mesh cache hit" in its log) and its wall time holds no meshing. Called by
``python setup.py --mesh-only``.

When the mesher refuses the blade surfaces, it names the check that failed but not where. The
build here also prints where: the irregular wall edges and the wall faces sharing two edges of
the cfMesh surface-topology check, the cells of non-positive volume left by the wall
projection and the fluid cells whose centre lies inside a blade, each with its position and its distance from the rotor axis. The blade geometry
(``assets/blade_geometry.py``: trailing-edge base, refinement boxes) is then changed near that
place. Only messages are added: the mesh, its checks and its cache are the solver's.
"""

import json
import time
from collections import Counter

import numpy as np

import openonda.fvm.mesh.cartesian.mesher as cartesian
from openonda.fvm.io.mesh_storage import save_native_mesh
from openonda.fvm.mesh.construction import build_or_load_mesh
from openonda.fvm.mesh.surface_classification import SurfaceIndex
from openonda.fvm.mesh.validation import MeshValidationError


def _where(point):
    return f"{np.round(point, 4).tolist()} (r = {np.hypot(point[1], point[2]):.4f} m)"


def _report_topology(mesh_data):
    """Print the places of the irregular wall edges and of wall faces sharing two edges."""
    faces = mesh_data["faces"]
    first_boundary = int(mesh_data["n_interior_faces"])
    nodes, offsets = cartesian.pack_face_nodes(faces)
    points = np.asarray(mesh_data["vertex_position"])
    edges = {}
    for face in range(first_boundary, len(faces)):
        ring = nodes[offsets[face] : offsets[face + 1]]
        for a, b in zip(ring, np.roll(ring, -1)):
            edges.setdefault((min(a, b), max(a, b)), []).append(face)
    centre = lambda face: points[nodes[offsets[face] : offsets[face + 1]]].mean(axis=0)
    for (a, b), owners in edges.items():
        if len(owners) > 2:
            print("irregular wall edge at", _where(0.5 * (points[a] + points[b])), flush=True)
    pairs = Counter(tuple(sorted(owners)) for owners in edges.values() if len(owners) == 2)
    for (face_a, face_b), count in pairs.items():
        if count >= 2:
            print("wall faces sharing two edges at", _where(0.5 * (centre(face_a) + centre(face_b))), flush=True)


def _install_reports():
    check_topology = cartesian._verify_cfmesh_surface_topology
    check_geometry = cartesian.validate_geometry
    check_inside = cartesian.validate_no_fluid_cell_centres_inside_surface

    def topology(mesh_data):
        try:
            return check_topology(mesh_data)
        except ValueError:
            _report_topology(mesh_data)
            raise

    def geometry(mesh_data, geometry_data):
        volumes = np.asarray(geometry_data["cell_volume"])
        bad = np.flatnonzero(~(volumes > 0.0))
        if len(bad):
            print(f"{len(bad)} cells of non-positive volume in a wall-projection trial:", flush=True)
            for point in np.asarray(geometry_data["cell_centre"])[bad[:20]]:
                print("  cell at", _where(point), flush=True)
        return check_geometry(mesh_data, geometry_data)

    def inside(cell_centres, triangles, tolerance=0.0):
        # Every centre inside, accepted (within the tolerance) or not, with its depth
        centres = np.asarray(cell_centres)
        index = SurfaceIndex.build(np.asarray(triangles, dtype=np.float64))
        found = index.is_inside(centres)
        if found.any():
            print(f"{int(found.sum())} fluid-cell centres inside a blade "
                  f"(tolerance {tolerance * 1e6:.0f} um):", flush=True)
            for point in centres[found][:200]:
                depth = index.nearest_point(point)[1]
                print("  cell at", _where(point), f"{depth * 1e6:.0f} um inside", flush=True)
        return check_inside(cell_centres, triangles, tolerance)

    cartesian._verify_cfmesh_surface_topology = topology
    cartesian.validate_no_fluid_cell_centres_inside_surface = inside
    cartesian.validate_geometry = geometry


def build_and_store(flow):
    """Build or load the mesh of ``flow`` (an FVMCase), store it, and print its size and time."""
    _install_reports()
    started = time.perf_counter()
    mesh, stored = build_or_load_mesh(flow.mesh, cache_path=flow.mesh_path)
    seconds = time.perf_counter() - started
    if not stored:
        flow.mesh_path.parent.mkdir(parents=True, exist_ok=True)
        save_native_mesh(mesh, flow.mesh_path)
    record = {
        "mesh": str(flow.mesh_path),
        "cells": int(mesh["n_cells"]),
        "faces": int(mesh["n_faces"]),
        "points": int(mesh["n_points"]),
        "loaded_from_cache": bool(stored),
        "seconds": round(seconds, 1),
    }
    report = mesh.get("mesh_generation")
    if isinstance(report, dict):
        for key in ("minimum_cell_volume", "max_non_orthogonality", "max_skewness"):
            if key in report:
                record[key] = float(np.asarray(report[key]))
        try:
            conformance = report["cartesian_report"]["diagnostics"]["quality"]["surface_conformance"]
            record["inside_centres_accepted"] = {
                patch: [int(value["accepted_inside_count"]), round(float(value["max_accepted_inside_depth"]) * 1e6, 1)]
                for patch, value in conformance.items()
            }  # count and deepest (um) per blade
        except (KeyError, TypeError):
            pass
    print(json.dumps(record, indent=2))
    return mesh
