"""Animate the particle wake shed by the moving flat plate, with its lift and drag.

    python -m postprocessing.render_flat_plate_animation                 README gallery GIF
    python -m postprocessing.render_flat_plate_animation presentation    full-HD video for slides

Each frame is one saved state of the animated run (``ANIMATED_CASE`` in ``setup.py``): the
particles, coloured by their vorticity, and the plate. The inset shows the lift and drag
coefficients up to that time. The frames of the video stay in
``solution/exp_moving_aoa12/presentation_frames/``.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from openonda import gallery
from openonda.video import PRESENTATION_DIR

if TYPE_CHECKING:
    from matplotlib.figure import Figure
    import pyvista as pv

CASE_DIR = Path(__file__).resolve().parents[1]
RUN = "exp_moving_aoa12"
SOLUTION_DIR = CASE_DIR / "solution" / RUN
FORCES = CASE_DIR / "samples" / RUN / "vlm_forces.csv"
NAME = "flat_plate_wake"

CHORD = 1.0  # m
PLATE_SPEED = 10.0  # m/s, after the ramp
PARTICLE_SPACING = PLATE_SPEED * 0.0125  # m, the travel in one time step
FORMATS = {
    "gif": gallery.FrameFormat(inset=(0.64, 0.70, 0.32, 0.24), bar=(0.045, 0.52, 0.04, 0.28)),
    "presentation": gallery.video_format(
        inset=(0.72, 0.74, 0.22, 0.16), bar=(0.04, 0.58, 0.016, 0.27)
    ),
}
# Camera distance and height of the focal point above the wake centre, per extent of the final wake
FRAMING = {"gif": (1.6, 0.1), "presentation": (1.35, 0.03)}
TOWARD_CAMERA = (0.3, -1.0, 1.0)  # above and beside the plate


def draw_forces(
    figure: Figure, time: float, forces: pd.DataFrame, layout: gallery.FrameFormat
) -> None:
    """Add the lift and drag coefficients over the distance travelled in chords."""
    inset = gallery.add_inset(figure, layout)
    times = forces["time"].to_numpy()
    travel = times * PLATE_SPEED / CHORD
    for column, label, colour in (
        ("lift_coefficient", "$C_L$", gallery.ORANGE),
        ("drag_coefficient", "$C_D$", gallery.GREEN),
    ):
        values = forces[column].to_numpy()
        gallery.trace(inset, layout, travel, values, times <= time + 1e-9, colour, label=label)
    inset.set_xlim(0.0, 25.0)
    inset.set_ylim(-0.25, 1.5)  # below zero, so that the small drag stays clear of the axis
    inset.set_xticks((0, 10, 20))
    inset.set_yticks((0.0, 0.5, 1.0))
    inset.set_xlabel(r"$t\,U_\infty/c$")
    inset.legend(
        loc="center right",
        bbox_to_anchor=(1.06, 0.4),
        ncols=2,
        handlelength=1.1,
        handletextpad=0.4,
        columnspacing=0.8,
    )


def main() -> None:
    """Render the GIF or the video."""
    arguments = gallery.animation_arguments(__doc__).parse_args()
    layout = FORMATS[arguments.format]
    forces = pd.read_csv(FORCES)
    files = gallery.saved_files(SOLUTION_DIR, ("vpm", "vlm"))

    # The final wake sets the colour scale and the view of every frame
    _, (wake, plate) = next(gallery.read_states(files[-1:]))
    maximum = float(np.ceil(np.linalg.norm(wake["vorticity"], axis=1).max()))
    lower, upper = np.sort([wake.bounds, plate.bounds], axis=0)
    lower, upper = lower[::2], upper[1::2]
    extent = float(np.max(upper - lower))
    distance, rise = FRAMING[arguments.format]
    view = gallery.oblique_view(
        0.5 * (lower + upper), TOWARD_CAMERA, distance * extent, shift=(0.0, rise * extent)
    )
    look = gallery.ParticleLook(0.8 * PARTICLE_SPACING, cut=0.15 * maximum, opaque=0.7 * maximum)

    def draw(plotter: pv.Plotter, _time: float, data: list[pv.DataSet]) -> None:
        particles, surface = data
        if particles.n_points:  # none before the plate starts to move
            gallery.add_vorticity(
                plotter, layout, view, particles.points, particles["vorticity"], maximum, look
            )
        plotter.add_mesh(surface, color=gallery.BODY_COLOUR, smooth_shading=True)

    def annotate(figure: Figure, time: float) -> None:
        gallery.add_vorticity_scale(figure, layout, maximum, loc="left")
        draw_forces(figure, time, forces, layout)

    frames = gallery.render_frames(layout, view, gallery.read_states(files), draw, annotate)
    if layout.video:
        output = arguments.output or PRESENTATION_DIR / f"{NAME}.mp4"
        gallery.write_video(frames, output, SOLUTION_DIR / "presentation_frames")
    else:
        output = arguments.output or CASE_DIR / "media" / f"{NAME}.gif"
        gallery.write_gif(list(frames), output, 1.0 / arguments.fps, hold=1.0)


if __name__ == "__main__":
    main()
