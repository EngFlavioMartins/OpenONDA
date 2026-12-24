"""Animate the particle wakes of the four rotors, with their thrust and power.

    python -m postprocessing.render_quadcopter_animation                 README gallery GIF
    python -m postprocessing.render_quadcopter_animation presentation    full-HD video for slides

Each frame is one saved state: the particles, in the colour of the rotor that shed them and
brightened by their vorticity, and the blades. The inset shows the thrust and power coefficients,
averaged over the rotors, up to that time. The frames of the video stay in
``solution/quadcopter/presentation_frames/``.
"""

from __future__ import annotations

import json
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
SOLUTION_DIR = CASE_DIR / "solution" / "quadcopter"
FORCES = CASE_DIR / "samples" / "quadcopter" / "vlm_surface_forces.csv"
NAME = "quadcopter_flow"

PARTICLE_SPACING = (0.15 - 0.03) / 12  # m, blade span over 12 panels
FORMATS = {
    "gif": gallery.FrameFormat(inset=(0.64, 0.6, 0.32, 0.22), font_size=20.0),
    "presentation": gallery.video_format(inset=(0.72, 0.66, 0.22, 0.16), font_size=20.0),
}
# Camera distance and shift of the focal point right of the wake, per height of the final wake:
# the wake clears the inset and, in the video, the bottom edge
FRAMING = {"gif": (2.9, 0.17), "presentation": (3.3, 0.05)}
TOWARD_CAMERA = (-0.45, -1.0, 0.55)  # beside and above the vehicle
ROTOR_COLOURS = ("#3d9bff", "#ff4fa3", "#ffd23f", "#3fe0b8")  # of particle groups 1 to 4
CURVES = (  # column, factor, label and colour in the inset
    ("CT", 1.0e3, r"$10^3C_T$", gallery.ORANGE),
    ("CP", 1.0e4, r"$10^4C_P$", gallery.GREEN),
)


def performance() -> tuple[pd.DataFrame, float]:
    """Return the thrust and shaft-power coefficients averaged over the rotors, by time in s.

    The second value is the rotation period in s.
    """
    metadata = json.loads((SOLUTION_DIR / "vpm_metadata.json").read_text(encoding="utf-8"))
    vlm = metadata["configuration"]["numerics"]["vlm"]
    blade = vlm["surfaces"][0]
    # Rotor radius: the outer quarter-chord point of one blade
    segment = blade["geometry"]["wings"][0]["segments"][0]
    a, b, c, d = (np.asarray(segment["vertex_position"][key]) for key in "abcd")
    radius = max(np.linalg.norm((0.75 * le + 0.25 * te)[:2]) for le, te in ((a, d), (b, c)))
    omega = abs(blade["kinematics"]["angular_speed"])

    data = pd.read_csv(FORCES)
    data["rotor"] = data.surface.str.rsplit("_blade_", n=1).str[0]
    rotors = data.groupby(["rotor", "time"], as_index=False).agg(
        thrust=("force_z", "sum"), fluid_power=("rotational_power", "sum")
    )
    reference = vlm["density"] * np.pi * radius**2 * (omega * radius) ** 2
    rotors["CT"] = rotors.thrust / reference
    # The shaft gives what the fluid takes from the blades
    rotors["CP"] = -rotors.fluid_power / (reference * omega * radius)
    return rotors.groupby("time")[["CT", "CP"]].mean(), 2 * np.pi / omega


def draw_performance(
    figure: Figure,
    time: float,
    coefficients: pd.DataFrame,
    period: float,
    layout: gallery.FrameFormat,
) -> None:
    """Add the scaled thrust and power coefficients over the revolutions."""
    inset = gallery.add_inset(figure, layout)
    times = coefficients.index.to_numpy()
    revolutions = times / period
    settled = []  # values after the first revolution, which set the vertical range
    for column, factor, label, colour in CURVES:
        values = factor * coefficients[column].to_numpy()
        gallery.trace(inset, layout, revolutions, values, times <= time + 1e-9, colour, label=label)
        settled.append(values[revolutions > 1.0])
    inset.set_xlim(0.0, np.ceil(revolutions.max()))
    inset.set_ylim(np.floor(np.min(settled) - 0.5), np.ceil(np.max(settled) + 0.5))
    inset.locator_params(axis="both", nbins=3)
    inset.set_xlabel("revolutions")
    inset.legend(
        loc="lower center",
        bbox_to_anchor=(0.45, 0.98),
        ncols=2,
        fontsize=18 * layout.text,
        handlelength=1.0,
        handletextpad=0.4,
        columnspacing=0.8,
    )


def main() -> None:
    """Render the GIF or the video."""
    arguments = gallery.animation_arguments(__doc__).parse_args()
    layout = FORMATS[arguments.format]
    coefficients, period = performance()
    files = gallery.saved_files(SOLUTION_DIR, ("vpm", "vlm"))

    # Colour scale of every frame: the median over the states of their strong vorticity
    peaks = [
        np.percentile(np.linalg.norm(wake["vorticity"], axis=1), 99.5)
        for _, (wake, _) in gallery.read_states(files)
        if wake.n_points
    ]
    maximum = float(f"{np.median(peaks):.1g}")
    # The final wake sets the view
    _, (wake, _) = next(gallery.read_states(files[-1:]))
    lower, upper = np.array(wake.bounds)[::2], np.array(wake.bounds)[1::2]
    height = float(upper[2] - lower[2])
    distance, right = FRAMING[arguments.format]
    view = gallery.oblique_view(
        0.5 * (lower + upper), TOWARD_CAMERA, distance * height, shift=(right * height, 0.0)
    )
    look = gallery.ParticleLook(
        0.8 * PARTICLE_SPACING, cut=0.25 * maximum, opaque=0.7 * maximum, point_size=2.0
    )
    colormaps = [gallery.tinted_colormap(colour) for colour in ROTOR_COLOURS]

    def draw(plotter: pv.Plotter, _time: float, data: list[pv.DataSet]) -> None:
        particles, blades = data
        gallery.add_groups(
            plotter, layout, view, particles, maximum, look, colormaps, first_group=1
        )
        plotter.add_mesh(blades, color=gallery.BODY_COLOUR, smooth_shading=True)

    def annotate(figure: Figure, time: float) -> None:
        draw_performance(figure, time, coefficients, period, layout)

    frames = gallery.render_frames(layout, view, gallery.read_states(files), draw, annotate)
    if layout.video:
        output = arguments.output or PRESENTATION_DIR / f"{NAME}.mp4"
        gallery.write_video(frames, output, SOLUTION_DIR / "presentation_frames")
    else:
        output = arguments.output or CASE_DIR / "media" / f"{NAME}.gif"
        gallery.write_gif(list(frames), output, 1.0 / arguments.fps, hold=1.0)


if __name__ == "__main__":
    main()
