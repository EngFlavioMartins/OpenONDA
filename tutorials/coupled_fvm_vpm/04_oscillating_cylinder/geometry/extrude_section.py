"""Build the mesh of the 9.6 D span from its stored section, in minutes instead of hours.

section_wall_layer.npz holds one layer of cells: the octree section of the short span with its
cells split 2:1 in the wall layer and in the near wake, at the default sizes of the long span.
The extrusion puts the outer edges on the FVM domain and the wall points on the cylinder, and stops
when a cell, patch or wall vertex does not fit.

Usage, from the case directory:
    python -m geometry.extrude_section [--span 9.6]
"""

import argparse

from openonda.fvm.io.mesh_storage import load_native_mesh
from openonda.fvm.mesh.cartesian.extrusion import extrude_mesh_section
from openonda.fvm.mesh.construction import save_mesh

from setup import CASE_DIR, FULL_SPAN, flow_case, parse_options


def main() -> None:
    """Extrude the section and store the mesh in mesh/."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--span", type=float, default=FULL_SPAN, help="span [D]")
    span = parser.parse_args().span
    flow = flow_case(parse_options(["--span", str(span)]))
    mesh = extrude_mesh_section(
        load_native_mesh(CASE_DIR / "geometry/section_wall_layer.npz"),
        coordinate=0.0,
        levels=flow.mesh.levels,
        domain=flow.mesh.domain,
        surfaces=flow.mesh.source.surfaces,
    )
    path = CASE_DIR / f"mesh/section_span_{span:g}D_mesh.npz"
    path.parent.mkdir(exist_ok=True)
    save_mesh(mesh, path, flow.output)
    print(f"{mesh['n_cells']:,} cells in {path.relative_to(CASE_DIR)}")


if __name__ == "__main__":
    main()
