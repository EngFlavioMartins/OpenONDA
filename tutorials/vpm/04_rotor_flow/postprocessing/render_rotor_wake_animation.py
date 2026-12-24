"""Animate the particle wake of the three-bladed rotor, with its thrust and power.

    python -m postprocessing.render_rotor_wake_animation                 README gallery GIF
    python -m postprocessing.render_rotor_wake_animation presentation    full-HD video for slides

Each frame is one saved state, every third one in the GIF: the particles, coloured by their
vorticity, and the blades. The inset shows the thrust and power coefficients up to that time. The
frames of the video stay in ``solution/rotor/presentation_frames/``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from openonda import gallery
from openonda.video import PRESENTATION_DIR
from openonda.vpm.io.postprocess import accepted_history

if TYPE_CHECKING:
    from matplotlib.figure import Figure
    import pyvista as pv

CASE_DIR = Path(__file__).resolve().parents[1]
SOLUTION_DIR = CASE_DIR / "solution" / "rotor"
FORCES = CASE_DIR / "samples" / "rotor" / "vlm_forces.csv"
NAME = "rotor_flow"

# End of the colour scale, about 7 U/R: that of the tip vortices, exceeded at the root and blades
VORTICITY_MAXIMUM = 150.0  # 1/s
PARTICLE_SPACING = 0.012  # m
LOOK = gallery.ParticleLook(0.8 * PARTICLE_SPACING, cut=45.0, opaque=120.0, point_size=2.0)
FORMATS = {
    "gif": gallery.FrameFormat(
        inset=(0.64, 0.17, 0.32, 0.16), bar=(0.05, 0.62, 0.035, 0.26), font_size=20.0
    ),
    "presentation": gallery.video_format(
        inset=(0.72, 0.13, 0.22, 0.12), bar=(0.04, 0.62, 0.016, 0.25), font_size=20.0
    ),
}
STRIDE = {"gif": 3, "presentation": 1}  # saved states per frame
# Camera distance and shift of the focal point right of and above the wake centre, per extent of
# the final wake: the rotor stands near the left edge and the wake clears the inset
FRAMING = {"gif": (1.35, -0.05, -0.06), "presentation": (2.4, 0.03, -0.06)}
TOWARD_CAMERA = (-0.6, -1.0, 0.7)  # upstream of the rotor and above


def performance() -> tuple[pd.DataFrame, float]:
    """Return the thrust and power coefficients on the rotor disk, and the period in s."""
    metadata = json.loads((SOLUTION_DIR / "vpm_metadata.json").read_text(encoding="utf-8"))
    numerics = metadata["configuration"]["numerics"]
    vlm = numerics["vlm"]
    blade = vlm["surfaces"][0]
    # Rotor radius: the outermost quarter-chord point of the panels of one blade
    radius = 0.0
    for wing in blade["geometry"]["wings"]:
        for segment in wing["segments"]:
            b, c = (np.array(segment["vertex_position"][key]) for key in "bc")
            radius = max(radius, float(np.linalg.norm((0.75 * b + 0.25 * c)[1:])))
    speed = float(np.linalg.norm(numerics["freestream_velocity"]))
    period = 2 * np.pi / abs(float(blade["kinematics"]["angular_speed"]))
    data = accepted_history(pd.read_csv(FORCES), metadata)
    reference = 0.5 * vlm["density"] * speed**2 * np.pi * radius**2
    data["CT"] = data.force_x / reference
    data["CP"] = data.rotational_power / (reference * speed)
    return data, period


def draw_performance(
    figure: Figure,
    time: float,
    coefficients: pd.DataFrame,
    period: float,
    layout: gallery.FrameFormat,
) -> None:
    """Add the thrust and power coefficients over the revolutions."""
    inset = gallery.add_inset(figure, layout)
    times = coefficients["time"].to_numpy()
    for column, label, colour in (
        ("CT", "$C_T$", gallery.ORANGE),
        ("CP", "$C_P$", gallery.GREEN),
    ):
        values = coefficients[column].to_numpy()
        reached = times <= time + 1e-9
        gallery.trace(inset, layout, times / period, values, reached, colour, label=label)
    inset.set_xlim(0.0, 10.0)
    inset.set_ylim(0.4, 1.0)
    inset.set_xticks((0, 5, 10))
    inset.set_yticks((0.5, 0.75, 1.0))
    inset.set_xlabel("revolutions")
    inset.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 0.98),
        ncols=2,
        handlelength=1.0,
        handletextpad=0.4,
        columnspacing=0.8,
    )


def main() -> None:
    """Render the GIF or the video."""
    arguments = gallery.animation_arguments(__doc__).parse_args()
    layout = FORMATS[arguments.format]
    coefficients, period = performance()
    files = gallery.saved_files(SOLUTION_DIR, ("vpm", "vlm"), STRIDE[arguments.format])

    # The final wake sets the view of every frame
    _, (wake, _) = next(gallery.read_states(files[-1:]))
    lower, upper = np.array(wake.bounds)[::2], np.array(wake.bounds)[1::2]
    extent = float(np.max(upper - lower))
    distance, right, up = FRAMING[arguments.format]
    view = gallery.oblique_view(
        0.5 * (lower + upper),
        TOWARD_CAMERA,
        distance * extent,
        shift=(right * extent, up * extent),
    )

    def draw(plotter: pv.Plotter, _time: float, data: list[pv.DataSet]) -> None:
        particles, blades = data
        if particles.n_points:  # none before the rotor starts to turn
            gallery.add_vorticity(
                plotter,
                layout,
                view,
                particles.points,
                particles["vorticity"],
                VORTICITY_MAXIMUM,
                LOOK,
            )
        plotter.add_mesh(blades, color=gallery.BODY_COLOUR, smooth_shading=True)

    def annotate(figure: Figure, time: float) -> None:
        gallery.add_vorticity_scale(
            figure, layout, VORTICITY_MAXIMUM, font_size=24.0, pad=14.0, loc="left"
        )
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
