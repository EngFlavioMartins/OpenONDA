#!/usr/bin/env python3
"""Plot the cells and the velocity magnitude of the last saved step on the plane z = 0."""

import argparse
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyvista as pv
from matplotlib.collections import PolyCollection

from openonda import plotting as theme


def last_frame(collection: Path) -> tuple[float, Path]:
    """Return the time and file of the last entry of a ParaView collection."""
    entries = ET.parse(collection).getroot().iter("DataSet")
    time, name = max((float(e.get("timestep")), e.get("file")) for e in entries)
    return time, collection.parent / name


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solution", type=Path, default=Path("solution/fvm.pvd"))
    parser.add_argument("--output", type=Path, default=Path("figures/cartesian_mesher_slice.png"))
    parser.add_argument("--dpi", type=int, default=theme.DEFAULT_DPI)
    args = parser.parse_args()

    time, path = last_frame(args.solution)
    grid = pv.read(path).cell_data_to_point_data(pass_cell_data=True)
    plane = grid.slice(normal="z", origin=(0.0, 0.0, 0.0), generate_triangles=False)
    name = next(n for n in ("velocity", "U") if n in plane.cell_data)
    speed = np.linalg.norm(plane.cell_data[name], axis=1)

    faces = plane.faces if hasattr(plane, "faces") else plane.cells
    polygons, offset = [], 0
    while offset < len(faces):
        count = faces[offset]
        polygons.append(plane.points[faces[offset + 1 : offset + 1 + count], :2])
        offset += count + 1

    theme.set_thesis_style()
    fig, ax = plt.subplots(figsize=theme.figure_size("single"))
    cells = PolyCollection(polygons, array=speed, cmap="viridis", edgecolors="k", linewidths=0.2)
    ax.add_collection(cells)
    ax.autoscale_view()
    ax.set_aspect("equal")
    ax.set_xlabel("$x$ (m)")
    ax.set_ylabel("$y$ (m)")
    fig.colorbar(cells, ax=ax, label=f"$|u|$ (m/s) at $t={time:g}$ s")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=args.dpi)
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
