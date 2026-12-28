"""Render the wake of the flapping bat as PNG frames and a full-HD video.

Run from the case directory, after the case has written solution/ and samples/:
    python -m postprocessing.render_bat_animation pack      optional: keep only the drawn discs
    python -m postprocessing.render_bat_animation frames    one PNG per saved state
    python -m postprocessing.render_bat_animation video     H.264 video in docs/assets/presentation/

The steps and their options (--run, --frames, --index, --size, --fps) are described in
openonda/flow_render.py.
"""

from pathlib import Path

from openonda.flow_render import Force, Scene, main

from setup import BOX_BOUNDS, CELL_SIZE, PERIOD, WING_AREA

CASE_DIR = Path(__file__).resolve().parents[1]
FORCE_SCALE = 0.5 * WING_AREA  # N, rho U^2 A / 2 at rho = U = 1

SCENE = Scene(
    name="flapping_bat",
    title="Flapping bat, Re = 1000",
    fvm_bounds=BOX_BOUNDS,
    spacing=CELL_SIZE,
    period=PERIOD,
    view={
        "toward_camera": (0.45, -1.0, 0.45),
        "focal_point": (6.5, 0.0, 0.0),
        "distance": 22.0,
        "view_angle": 25.0,
    },
    orbit=30.0,
    wall_clearance=0.1,  # m, hides the wall-layer discs
    wall_fade=0.1,  # m
    maximum=3.0,  # 1/s
    cut=0.4,  # 1/s
    opaque=1.5,  # 1/s
    body_colour="#a58461",
    forces=(
        Force("total_force_z", r"$C_L$", "#9bd75a", FORCE_SCALE),
        Force("total_force_x", r"$C_D$", "#ffb347", FORCE_SCALE),
    ),
)

if __name__ == "__main__":
    main(SCENE, CASE_DIR)
