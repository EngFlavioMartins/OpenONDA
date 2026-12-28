"""Animate the wake of the wing, seen from above, with its lift and drag.

    python -m postprocessing.render_wing_flow_animation                 README gallery GIF
    python -m postprocessing.render_wing_flow_animation presentation    full-HD video for slides

Each frame is one saved state: the vorticity in the FVM domain and of the particles around it, and
the forces up to that time. The frames of the video stay in ``solution/presentation_frames/``.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from openonda import gallery
from openonda.signals import read_history

if TYPE_CHECKING:
    from matplotlib.figure import Figure
    import pyvista as pv

CASE_DIR = Path(__file__).resolve().parents[1]
SOLUTION_DIR = CASE_DIR / "solution"
NAME = "wing_flow"

CHORD = 1.0  # m
FREESTREAM_SPEED = 1.0  # m/s
FVM_DOMAIN = (-1.6, 2.56, -1.32, 1.24, -3.6, 3.6)  # m
# The GIF leaves out the particles on the camera's side of the mid-span plane, so that it shows.
HIDDEN = (-2.0, 3.0, -2.0, 2.0, 0.05, 4.0)  # m
VORTICITY_MAX = 3.0  # 1/s
# The weak vorticity of the wake sheet, which fills a long volume, is left out of the GIF.
OPACITY = np.concatenate([np.zeros(3), np.linspace(0.25, 1.0, gallery.COLOUR_STEPS - 3)])
LOOK = gallery.ParticleLook(
    disc_radius=0.8 * 0.04, cut=0.6, opaque=VORTICITY_MAX, point_size=2.0, opacity=OPACITY
)
CURVES = (  # column, label and colour in the inset
    ("lift_coefficient", "$C_L$", gallery.GREEN),
    ("drag_coefficient", "$C_D$", "#f4a261"),
)
FORCE_RANGE = (0.0, 0.6)  # the impulsive start above it is cut
START_UP = 2.0  # chords of travel, left out of the height of the labels
FORMATS = {
    "gif": gallery.FrameFormat(inset=(0.12, 0.17, 0.29, 0.24), bar=(0.89, 0.53, 0.035, 0.29)),
    "presentation": gallery.video_format(
        inset=(0.07, 0.13, 0.22, 0.16), bar=(0.925, 0.58, 0.016, 0.27)
    ),
}
VIEW_ANGLE = {"gif": 15.0, "presentation": 15.0 / 1.1}  # degrees
# The video takes evenly spaced states after the start-up of the flow.
VIDEO_START, VIDEO_INTERVAL = 8.0, 0.08  # s


def draw_forces(
    figure: Figure, time: float, forces: np.ndarray, layout: gallery.FrameFormat
) -> None:
    """Add the lift and drag coefficients over the convective time."""
    inset = gallery.add_inset(figure, layout)
    travel = forces["time"] * FREESTREAM_SPEED / CHORD
    reached = forces["time"] <= time + 1e-9
    for column, label, colour in CURVES:
        values = forces[column]
        gallery.trace(inset, layout, travel, values, reached, colour, limits=FORCE_RANGE)
        gallery.label_curve(inset, values[travel > START_UP].mean(), label, colour)
    inset.set_xlim(travel[0], travel[-1])
    inset.set_ylim(*FORCE_RANGE)
    inset.locator_params(axis="x", nbins=4)
    inset.set_yticks((FORCE_RANGE[0], sum(FORCE_RANGE) / 2, FORCE_RANGE[1]))
    inset.set_xlabel(r"$t\,U_\infty/c$")


def main() -> None:
    """Render the GIF or the video."""
    import pyvista as pv

    arguments = gallery.animation_arguments(__doc__, fps=12.0).parse_args()
    layout = FORMATS[arguments.format]
    # From above the suction side and downstream, the span across the picture
    view = gallery.oblique_view(
        (7.7, 0.6, 0.3),
        (25.2, 22.1, 27.8),
        43.5,
        view_up=(0.0, 1.0, 0.0),
        view_angle=VIEW_ANGLE[arguments.format],
    )
    files = gallery.saved_files(SOLUTION_DIR, ("fvm", "vpm"))
    if layout.video:
        files = [
            (time, paths)
            for time, paths in files
            if time >= VIDEO_START - 1e-6
            and abs(time / VIDEO_INTERVAL - round(time / VIDEO_INTERVAL)) < 1e-6
        ]
    forces = read_history(CASE_DIR / "samples/forces_history.csv")
    wing = pv.read(CASE_DIR / "geometry/naca4412_wing.stl")

    def draw(plotter: pv.Plotter, _time: float, data: list[pv.DataSet]) -> None:
        gallery.add_coupled_vorticity(
            plotter, layout, view, *data, FVM_DOMAIN, VORTICITY_MAX, LOOK, hidden=HIDDEN
        )
        gallery.add_box(plotter, FVM_DOMAIN, radius=0.025)
        plotter.add_mesh(wing, color=gallery.BODY_COLOUR, smooth_shading=True, specular=0.3)

    def annotate(figure: Figure, time: float) -> None:
        gallery.add_vorticity_scale(figure, layout, VORTICITY_MAX, x=0.2)
        draw_forces(figure, time, forces, layout)

    gallery.write_animation(
        gallery.render_frames(layout, view, gallery.read_states(files), draw, annotate),
        layout,
        arguments,
        NAME,
        media=CASE_DIR / "media",
        frame_folder=SOLUTION_DIR / "presentation_frames",
        hold=1.0,
    )


if __name__ == "__main__":
    main()
