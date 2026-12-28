"""Animate the wakes shed by the two heaving wings, with their lift.

    python -m postprocessing.render_heaving_wings_animation                 README banner GIF
    python -m postprocessing.render_heaving_wings_animation presentation    full-HD video for slides

Each frame is one saved state of the run ``CASE``: the particles, in the colour of the wing that
shed them and brightened by their vorticity, and the wings. The inset shows the lift coefficient of
each wing up to that time. The GIF plays at half the physical speed unless ``--speed`` is given.
The frames of the video stay in ``solution/<case>/presentation_frames/``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from openonda import gallery
from openonda.video import PRESENTATION_DIR

if TYPE_CHECKING:
    from matplotlib.figure import Figure
    import pyvista as pv

CASE_DIR = Path(__file__).resolve().parents[1]
CASE = "in_phase"  # the run to animate: single, in_phase or anti_phase
SOLUTION_DIR = CASE_DIR / "solution" / CASE
FORCES = CASE_DIR / "samples" / CASE / "vlm_surface_forces.csv"
NAME = "heaving_wings"

PARTICLE_SPACING = 0.02  # m
FORMATS = {
    "gif": gallery.FrameFormat(inset=(0.735, 0.6, 0.235, 0.27), size=(1280, 460), height=4.6),
    "presentation": gallery.video_format(inset=(0.75, 0.72, 0.2, 0.16)),
}
CAMERA_DISTANCE = {"gif": 1.9, "presentation": 3.0}  # per streamwise extent of the wing pair
WAKE_SHIFT = 0.78  # of the focal point downstream of the wings, per the same extent
TOWARD_CAMERA = (-0.15, 1.0, 0.9)  # beside and above, with the wings at the left
WING_COLOURS = {"fore_wing": gallery.ORANGE, "hind_wing": gallery.GREEN}  # by particle group


def wing_loads() -> pd.DataFrame:
    """Return the sampled forces of each wing, with the lift coefficient on its own area."""
    data = pd.read_csv(FORCES).sort_values(["time", "surface"])
    metadata = json.loads((SOLUTION_DIR / "vpm_metadata.json").read_text(encoding="utf-8"))
    numerics = metadata["configuration"]["numerics"]
    vlm = numerics["vlm"]
    speed = np.linalg.norm(numerics["freestream_velocity"])
    area = {surface["name"]: surface["geometry"]["refs"]["area"] for surface in vlm["surfaces"]}
    reference = 0.5 * vlm["density"] * speed**2 * data.surface.map(area)
    return data.assign(lift_coefficient=data.force_z / reference)


def motion_period(loads: pd.DataFrame) -> float:
    """Return the heave period in s from the sampled heave velocity of the fore wing."""
    fore = loads[loads.surface == "fore_wing"]
    peaks, _ = find_peaks(fore.translation_velocity_z)
    return float(np.median(np.diff(fore.time.to_numpy()[peaks])))


def draw_lift(
    figure: Figure, time: float, loads: pd.DataFrame, period: float, layout: gallery.FrameFormat
) -> None:
    """Add the lift coefficient of each wing over the heave cycles."""
    inset = gallery.add_inset(figure, layout)
    for surface, rows in loads.groupby("surface"):
        times = rows["time"].to_numpy()
        gallery.trace(
            inset,
            layout,
            times / period,
            rows["lift_coefficient"].to_numpy(),
            times <= time + 1e-9,
            WING_COLOURS[surface],
            label=surface.split("_")[0],
        )
    cycles = loads["time"] / period
    started = loads["lift_coefficient"][cycles > 0.5]  # without the impulsive start
    inset.set_xlim(0.0, np.ceil(cycles.max()))
    inset.set_ylim(np.floor(2 * started.min()) / 2, np.ceil(2 * started.max()) / 2)
    inset.locator_params(axis="both", nbins=3)
    inset.set_xlabel(r"$t\,f$")
    inset.set_ylabel(r"$C_L$")
    inset.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 0.97),
        ncols=2,
        handlelength=1.1,
        handletextpad=0.4,
        columnspacing=0.8,
    )


def main() -> None:
    """Render the GIF or the video."""
    parser = gallery.animation_arguments(__doc__, fps=None)
    parser.add_argument("--speed", type=float, default=0.5, help="GIF: 1 is real time")
    arguments = parser.parse_args()
    layout = FORMATS[arguments.format]
    loads = wing_loads()
    period = motion_period(loads)
    files = gallery.saved_files(SOLUTION_DIR, ("vpm", "vlm"))

    # The final state sets the colour scale and the view of every frame
    _, (wake, wings) = next(gallery.read_states(files[-1:]))
    maximum = float(f"{np.percentile(np.linalg.norm(wake['vorticity'], axis=1), 99):.1g}")
    lower, upper = np.array(wings.bounds)[::2], np.array(wings.bounds)[1::2]
    extent = float(upper[0] - lower[0])
    focal_point = 0.5 * (lower + upper) - np.array([WAKE_SHIFT * extent, 0.0, 0.0])
    distance = CAMERA_DISTANCE[arguments.format] * extent
    view = gallery.oblique_view(focal_point, TOWARD_CAMERA, distance)
    look = gallery.ParticleLook(
        0.8 * PARTICLE_SPACING,
        cut=0.25 * maximum,
        opaque=0.7 * maximum,
        point_size=2.5,
        opacity=np.linspace(0.15, 1.0, gallery.COLOUR_STEPS),
    )
    colormaps = [gallery.tinted_colormap(colour) for colour in WING_COLOURS.values()]

    def draw(plotter: pv.Plotter, _time: float, data: list[pv.DataSet]) -> None:
        particles, surface = data
        gallery.add_groups(plotter, layout, view, particles, maximum, look, colormaps)
        plotter.add_mesh(surface, color=gallery.BODY_COLOUR, smooth_shading=True)

    def annotate(figure: Figure, time: float) -> None:
        draw_lift(figure, time, loads, period, layout)

    frames = gallery.render_frames(layout, view, gallery.read_states(files), draw, annotate)
    if layout.video:
        output = arguments.output or PRESENTATION_DIR / f"{NAME}.mp4"
        gallery.write_video(frames, output, SOLUTION_DIR / "presentation_frames")
    else:
        output = arguments.output or CASE_DIR / "media" / f"{NAME}.gif"
        steps = np.diff([time for time, _ in files]) / arguments.speed
        gallery.write_gif(list(frames), output, [*steps, 1.0])


if __name__ == "__main__":
    main()
