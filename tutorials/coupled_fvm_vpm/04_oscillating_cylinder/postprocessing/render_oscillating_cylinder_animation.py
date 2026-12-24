"""Animate the wake of the elastically mounted cylinder, with its lift and displacement.

    python -m postprocessing.render_oscillating_cylinder_animation                 GIF
    python -m postprocessing.render_oscillating_cylinder_animation presentation    full-HD video

The GIF shows the last two natural periods, the video every saved state. ``--run`` names the folder
of the run below ``solution/`` and ``samples/``; ``--run .`` is the run of the short span. The
fields and the particles are saved in the inertial frame, so the FVM box moves with the cylinder.
The frames of the video stay in ``presentation_frames/`` beside the fields of the run.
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
NAME = "oscillating_cylinder"

DIAMETER = 1.0  # m
FREESTREAM_SPEED = 1.0  # m/s
GIF_LENGTH = 14.0  # s at the end of the run, two natural periods
VORTICITY_MAX = 3.0  # 1/s; the boundary layer saturates
LOOK = gallery.ParticleLook(
    disc_radius=0.8 * 0.06, cut=0.3, opaque=2.0, opacity=np.linspace(0.0, 1.0, gallery.COLOUR_STEPS)
)
FORMATS = {
    "gif": gallery.FrameFormat(
        inset=(0.12, 0.17, 0.27, 0.17), bar=(0.84, 0.60, 0.035, 0.24), depth_peeling=True
    ),
    "presentation": gallery.video_format(
        inset=(0.07, 0.13, 0.22, 0.16), bar=(0.90, 0.58, 0.016, 0.27)
    ),
}


def draw_history(
    figure: Figure,
    time: float,
    curves: list[tuple[str, str, np.ndarray, np.ndarray]],
    window: tuple[float, float],
    layout: gallery.FrameFormat,
) -> None:
    """Add the lift coefficient and the displacement over the convective time of ``window`` in s."""
    inset = gallery.add_inset(figure, layout)
    travel_per_time = FREESTREAM_SPEED / DIAMETER
    for label, colour, times, values in curves:
        shown = (times >= window[0] - 1e-9) & (times <= window[1] + 1e-9)
        times, values = times[shown], values[shown]
        gallery.trace(
            inset,
            layout,
            times * travel_per_time,
            values,
            times <= time + 1e-9,
            colour,
            label=label,
        )
    inset.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), handlelength=1.0, handletextpad=0.4)
    inset.set_xlim(window[0] * travel_per_time, window[1] * travel_per_time)
    inset.locator_params(axis="both", nbins=3)
    inset.set_xlabel(r"$t\,U_\infty/D$")


def main() -> None:
    """Render the GIF or the video."""
    import pyvista as pv

    parser = gallery.animation_arguments(__doc__)
    parser.add_argument("--run", default="span_9.6D", help="folder of the run below solution/")
    parser.add_argument("--stride", type=int, default=1, help="draw every STRIDE-th saved state")
    arguments = parser.parse_args()
    layout = FORMATS[arguments.format]
    solution, samples = CASE_DIR / "solution" / arguments.run, CASE_DIR / "samples" / arguments.run
    files = gallery.saved_files(solution, ("fvm", "vpm"), arguments.stride)
    if not layout.video:
        files = [state for state in files if state[0] >= files[-1][0] - GIF_LENGTH - 1e-6]
    window = files[0][0], files[-1][0]
    forces = read_history(samples / "forces_history.csv")
    motion = read_history(samples / "motion_history.csv")
    curves = [
        ("$C_L$", gallery.ORANGE, forces["time"], forces["lift_coefficient"]),
        ("$y/D$", gallery.GREEN, motion["time"], motion["displacement_y"] / DIAMETER),
    ]
    low, high = pv.read(files[0][1][0]).bounds[4:]
    # From the side, the axis of the cylinder upright and the wake across the picture; from
    # farther away for a longer span
    view = gallery.oblique_view(
        (10.5, 0.0, -1.2), (0.5, -1.0, 0.6), 50.0 + 1.6 * (high - low), view_angle=17.0
    )

    def draw(plotter: pv.Plotter, time: float, data: list[pv.DataSet]) -> None:
        box = data[0].bounds
        gallery.add_coupled_vorticity(plotter, layout, view, *data, box, VORTICITY_MAX, LOOK)
        gallery.add_box(plotter, box, radius=0.04)
        displacement = np.interp(time, motion["time"], motion["displacement_y"])
        cylinder = pv.Cylinder(
            center=(0.0, displacement, 0.0),
            direction=(0.0, 0.0, 1.0),
            radius=0.5 * DIAMETER,
            height=high - low,
            resolution=120,
        )
        plotter.add_mesh(cylinder, color=gallery.BODY_COLOUR, smooth_shading=True, specular=0.3)

    def annotate(figure: Figure, time: float) -> None:
        gallery.add_vorticity_scale(figure, layout, VORTICITY_MAX)
        draw_history(figure, time, curves, window, layout)

    gallery.write_animation(
        gallery.render_frames(layout, view, gallery.read_states(files), draw, annotate),
        layout,
        arguments,
        NAME,
        media=CASE_DIR / "media",
        frame_folder=solution / "presentation_frames",
    )


if __name__ == "__main__":
    main()
