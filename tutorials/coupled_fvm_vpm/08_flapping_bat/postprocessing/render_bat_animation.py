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

CASE_DIR = Path(__file__).resolve().parents[1]
BOX_BOUNDS = (-2.7, 3.3, -4.5, 4.5, -2.4, 2.4)  # m, the FVM box of setup.py
CELL_SIZE = 1.0 / 16.0  # m, the particle spacing of setup.py
STROUHAL_NUMBER = 0.25  # St = f H / U of setup.py
TIP_EXCURSION = 1.04  # m, H of setup.py
PERIOD = TIP_EXCURSION / STROUHAL_NUMBER  # s, one wing beat at U = 1 m/s
WING_AREA = 2.66  # m^2, the reference area of the forces
DYNAMIC_PRESSURE_AREA = 0.5 * WING_AREA  # rho U^2 A / 2 at rho = U = 1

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
        Force("total_force_z", r"$C_L$", "#9bd75a", DYNAMIC_PRESSURE_AREA),
        Force("total_force_x", r"$C_D$", "#ffb347", DYNAMIC_PRESSURE_AREA),
    ),
)

if __name__ == "__main__":
    main(SCENE, CASE_DIR)
