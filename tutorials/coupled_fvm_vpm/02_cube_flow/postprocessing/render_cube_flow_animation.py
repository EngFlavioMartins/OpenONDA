"""Animate the coupled cube wake, with its drag.

    python -m postprocessing.render_cube_flow_animation                 README gallery GIF
    python -m postprocessing.render_cube_flow_animation presentation    full-HD video for slides

Each frame is one saved state: the vorticity in the FVM domain and of the particles around it, and
the drag up to that time. ``--run`` takes the states of another run folder, with ``solution/`` and
``samples/``; the video reads its ``samples/vorticity_points.pvd`` where there is one. The frames of
the video stay in ``solution/presentation_frames/`` of the run.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from openonda import gallery
from openonda.signals import read_history
from openonda.video import VORTICITY_POINTS, read_vorticity_points, vorticity_point_states

if TYPE_CHECKING:
    from matplotlib.figure import Figure
    import pyvista as pv

CASE_DIR = Path(__file__).resolve().parents[1]
NAME = "cube_flow"

CUBE_SIDE = 1.0  # m
FREESTREAM_SPEED = 1.0  # m/s
FVM_DOMAIN = (-1.8, 5.085, -1.8, 1.8, -1.8, 1.8)  # m
# The GIF leaves these particles out, so that the FVM plane shows.
HIDDEN = (-1.0, 5.5, -2.5, -0.115, -0.05, 1.45)  # m
VORTICITY_MAX = 5.0  # 1/s
# The weak vorticity is transparent, so that it does not veil the hairpin vortices.
LOOK = gallery.ParticleLook(disc_radius=0.8 * 0.045, cut=0.6, opaque=4.0)
FORMATS = {
    "gif": gallery.FrameFormat(inset=(0.12, 0.17, 0.29, 0.24), bar=(0.89, 0.53, 0.035, 0.29)),
    "presentation": gallery.video_format(
        inset=(0.07, 0.13, 0.22, 0.16), bar=(0.925, 0.58, 0.016, 0.27)
    ),
}
# The video is framed closer, with the FVM domain at the left edge and the wake reaching the right.
VIEWS = {
    "gif": gallery.oblique_view(
        (9.957, -0.855, 0.546),
        (25.215, -27.760, 22.077),
        43.52,
        view_up=(-0.351, 0.366, 0.862),
        view_angle=15.0,
    ),
    "presentation": gallery.oblique_view(
        (7.4, -0.6, 0.3), (16.0, -30.0, 20.0), 44.0, view_angle=13.0
    ),
}
DRAG_RANGE = {"gif": (0.5, 1.5), "presentation": (0.75, 1.25)}


def draw_drag(
    figure: Figure,
    time: float,
    forces: np.ndarray,
    limits: tuple[float, float],
    layout: gallery.FrameFormat,
) -> None:
    """Add the drag coefficient over the convective time."""
    inset = gallery.add_inset(figure, layout)
    travel, drag = forces["time"] * FREESTREAM_SPEED / CUBE_SIDE, forces["drag_coefficient"]
    reached = forces["time"] <= time + 1e-9
    gallery.trace(inset, layout, travel, drag, reached, gallery.GREEN, limits=limits)
    gallery.label_curve(inset, drag.mean(), "$C_D$", gallery.GREEN)
    inset.set_xlim(travel[0], travel[-1])
    inset.set_ylim(*limits)
    inset.locator_params(axis="x", nbins=4)
    inset.set_yticks((limits[0], sum(limits) / 2, limits[1]))
    inset.set_xlabel(r"$t\,U_\infty/D$")


def main() -> None:
    """Render the GIF or the video."""
    import pyvista as pv

    parser = gallery.animation_arguments(__doc__, fps=12.0)
    parser.add_argument("--run", type=Path, default=CASE_DIR, help="folder of the run")
    arguments = parser.parse_args()
    layout, view = FORMATS[arguments.format], VIEWS[arguments.format]
    solution, samples = arguments.run / "solution", arguments.run / "samples"
    forces = read_history(samples / "forces_history.csv")
    # The points of a run that kept them hold what the video draws of the fields.
    packed = layout.video and (samples / f"{VORTICITY_POINTS}.pvd").exists()
    if packed:
        states = (
            (time, read_vorticity_points(path)) for time, path in vorticity_point_states(samples)
        )
    else:
        states = gallery.read_states(gallery.saved_files(solution, ("fvm", "vpm")))

    def draw(plotter: pv.Plotter, _time: float, data: list) -> None:
        if packed:
            gallery.add_vorticity(plotter, layout, view, *data, VORTICITY_MAX, LOOK)
        else:
            gallery.add_coupled_vorticity(
                plotter, layout, view, *data, FVM_DOMAIN, VORTICITY_MAX, LOOK, hidden=HIDDEN
            )
        gallery.add_box(plotter, FVM_DOMAIN, radius=0.025)
        cube = pv.Cube(x_length=CUBE_SIDE, y_length=CUBE_SIDE, z_length=CUBE_SIDE)
        plotter.add_mesh(cube, color=gallery.BODY_COLOUR, smooth_shading=True, specular=0.3)

    def annotate(figure: Figure, time: float) -> None:
        gallery.add_vorticity_scale(figure, layout, VORTICITY_MAX, x=0.2)
        draw_drag(figure, time, forces, DRAG_RANGE[arguments.format], layout)

    gallery.write_animation(
        gallery.render_frames(layout, view, states, draw, annotate),
        layout,
        arguments,
        NAME,
        media=CASE_DIR / "media",
        frame_folder=solution / "presentation_frames",
        hold=1.0,
    )


if __name__ == "__main__":
    main()
