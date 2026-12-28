"""Animate the developed cylinder wake over four shedding periods.

    python -m postprocessing.render_cylinder_animation                 README gallery GIF
    python -m postprocessing.render_cylinder_animation presentation    full-HD video for slides

Each frame is one saved state of the run ``base`` of the study: the vorticity in the FVM domain and
of the particles around it, and the lift and drag up to that time. The frames of the video stay in
``presentation_frames/`` beside the fields of the run.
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
RUN_DIR = CASE_DIR / "solution/study/base"
SOLUTION_DIR = RUN_DIR / "solution"
NAME = "cylinder_shedding"

DIAMETER = 1.0  # m
FREESTREAM_SPEED = 1.0  # m/s
# The four periods between rises of the lift through zero return the wake to its first phase.
START_TIME = 31.56  # s, in developed shedding
END_TIME = START_TIME + 4 * 5.47 - 0.1  # s

HEIGHT = 1.0  # m, drawn span of the planar flow
FVM_DOMAIN = (-2.4, 4.4, -2.4, 2.4, -0.5 * HEIGHT, 0.5 * HEIGHT)  # m
VORTICITY_MAX = 1.5  # 1/s
LOOK = gallery.ParticleLook(
    disc_radius=0.8 * 0.04, cut=0.3, opaque=1.2, opacity=np.linspace(0.0, 1.0, gallery.COLOUR_STEPS)
)
CURVES = (  # column, label and colour in the inset
    ("lift_coefficient", "$C_L$", gallery.ORANGE),
    ("drag_coefficient", "$C_D$", gallery.GREEN),
)
FORMATS = {
    "gif": gallery.FrameFormat(
        inset=(0.12, 0.17, 0.29, 0.24), bar=(0.80, 0.53, 0.04, 0.29), depth_peeling=True
    ),
    "presentation": gallery.video_format(
        inset=(0.07, 0.13, 0.22, 0.16), bar=(0.90, 0.58, 0.016, 0.27)
    ),
}
# Point in the middle of the picture in m; the FVM domain stands farther left in the 16:9 picture.
FOCAL_POINT = {"gif": (6.5, 0.2, 0.0), "presentation": (7.2, 0.9, 0.0)}


def draw_forces(
    figure: Figure, time: float, forces: np.ndarray, layout: gallery.FrameFormat
) -> None:
    """Add the lift and drag coefficients over the convective time."""
    inset = gallery.add_inset(figure, layout)
    travel = forces["time"] * FREESTREAM_SPEED / DIAMETER
    reached = forces["time"] <= time + 1e-9
    for column, label, colour in CURVES:
        gallery.trace(inset, layout, travel, forces[column], reached, colour)
        gallery.label_curve(inset, forces[column].mean(), label, colour)
    inset.set_xlim(travel[0], travel[-1])
    inset.set_ylim(-0.6, 1.6)
    inset.set_yticks((-0.5, 0.5, 1.5))
    inset.locator_params(axis="x", nbins=3)
    inset.set_xlabel(r"$t\,U_\infty/D$")


def main() -> None:
    """Render the GIF or the video."""
    import pyvista as pv

    arguments = gallery.animation_arguments(__doc__).parse_args()
    layout = FORMATS[arguments.format]
    view = gallery.oblique_view(
        FOCAL_POINT[arguments.format], (0.9, -0.9, 1.2), 36.0, view_angle=17.0
    )
    files = [
        state
        for state in gallery.saved_files(SOLUTION_DIR, ("fvm", "vpm"))
        if START_TIME - 1e-6 <= state[0] <= END_TIME + 1e-6
    ]
    forces = read_history(RUN_DIR / "samples/forces_history.csv")
    forces = forces[(forces["time"] >= START_TIME - 1e-9) & (forces["time"] <= END_TIME + 1e-9)]
    cylinder = pv.Cylinder(
        direction=(0.0, 0.0, 1.0), radius=0.5 * DIAMETER, height=HEIGHT, resolution=120
    )

    def draw(plotter: pv.Plotter, _time: float, data: list[pv.DataSet]) -> None:
        gallery.add_coupled_vorticity(plotter, layout, view, *data, FVM_DOMAIN, VORTICITY_MAX, LOOK)
        gallery.add_box(plotter, FVM_DOMAIN, radius=0.04)
        plotter.add_mesh(cylinder, color=gallery.BODY_COLOUR, smooth_shading=True, specular=0.3)

    def annotate(figure: Figure, time: float) -> None:
        gallery.add_vorticity_scale(figure, layout, VORTICITY_MAX)
        draw_forces(figure, time, forces, layout)

    frames = gallery.render_frames(layout, view, gallery.read_states(files), draw, annotate)
    gallery.write_animation(
        frames,
        layout,
        arguments,
        NAME,
        media=CASE_DIR / "media",
        frame_folder=SOLUTION_DIR / "presentation_frames",
    )


if __name__ == "__main__":
    main()
