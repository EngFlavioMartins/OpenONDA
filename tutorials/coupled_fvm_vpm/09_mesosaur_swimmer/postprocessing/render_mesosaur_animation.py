"""Render the wake of the mesosaur swimmer as PNG frames and a full-HD video.

Run from the case directory, after the case has written solution/ and samples/:
    python -m postprocessing.render_mesosaur_animation pack      optional: keep only the drawn discs
    python -m postprocessing.render_mesosaur_animation frames    one PNG per saved state
    python -m postprocessing.render_mesosaur_animation video     H.264 video in docs/assets/presentation/

The steps and their options (--run, --frames, --index, --size, --fps) are described in
openonda/flow_render.py.
"""

from pathlib import Path

from openonda.flow_render import Force, Scene, main

from setup import BOX_BOUNDS, CELL_SIZE, REYNOLDS_NUMBER, STROUHAL_NUMBER, tail_beat_period

CASE_DIR = Path(__file__).resolve().parents[1]

SCENE = Scene(
    name="mesosaur_swimmer",
    title=f"Mesosaur swimmer, Re = {REYNOLDS_NUMBER:g}",
    fvm_bounds=BOX_BOUNDS,
    spacing=CELL_SIZE,
    period=tail_beat_period(STROUHAL_NUMBER),
    view={
        "toward_camera": (0.35, -1.0, 0.5),
        "focal_point": (1.6, 0.0, 0.0),
        "distance": 7.5,
        "view_angle": 25.0,
    },
    orbit=40.0,
    wall_clearance=0.05,  # m, hides the wall-layer discs
    wall_fade=0.04,  # m
    maximum=8.0,  # 1/s
    cut=0.6,  # 1/s
    opaque=3.0,  # 1/s
    forces=(Force("drag_coefficient", r"$C_x$", "#9bd75a"),),
)

if __name__ == "__main__":
    main(SCENE, CASE_DIR)
