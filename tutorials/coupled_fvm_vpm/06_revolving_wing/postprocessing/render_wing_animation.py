"""Render the vortices of the revolving wing as PNG frames and a full-HD video.

Run from the case directory, after the case has written solution/ and samples/:
    python -m postprocessing.render_wing_animation pack      optional: keep only the drawn discs
    python -m postprocessing.render_wing_animation frames    one PNG per saved state
    python -m postprocessing.render_wing_animation video     H.264 video in docs/assets/presentation/

The steps and their options (--run, --frames, --index, --size, --fps) are described in
openonda/flow_render.py. The scene is drawn in the inertial frame for the default run of setup.py,
which gives the angle of the FVM box at every time; the view has a wake of 135 degrees in frame.
"""

from pathlib import Path

from openonda.flow_render import Force, Scene, main

from setup import (
    ACCELERATION_DISTANCE,
    ANGULAR_SPEED,
    CELL_SIZE,
    CHORD,
    DENSITY,
    RAMP_ROUNDING,
    REFERENCE_SPEED,
    SPAN,
    LinearSpinUp,
    acceleration_time,
    box_bounds,
    variant_name,
)

CASE_DIR = Path(__file__).resolve().parents[1]
REVOLUTION = LinearSpinUp(
    angular_speed=ANGULAR_SPEED,
    rotation_axis=(0.0, 0.0, 1.0),
    acceleration_time=acceleration_time(ACCELERATION_DISTANCE),
    rounding=RAMP_ROUNDING,
)

SCENE = Scene(
    name="revolving_wing",
    title="Revolving wing, Re = 1500",
    fvm_bounds=box_bounds(),
    box_angle=REVOLUTION.rotation_angle,
    variant=variant_name(),
    spacing=CELL_SIZE,
    period=CHORD / REFERENCE_SPEED,
    force_start=0.0,  # the inset shows the lift from rest
    view={
        "toward_camera": (0.0, -1.0, 0.9),
        "focal_point": (0.5, 1.6, -0.4),
        "distance": 17.0,
        "view_angle": 25.0,
    },
    orbit=30.0,
    wall_clearance=0.05,  # m, hides the wall-layer discs
    wall_fade=0.05,  # m
    maximum=10.0,  # 1/s
    cut=0.8,  # 1/s
    opaque=4.0,  # 1/s
    forces=(
        Force(
            "total_force_z", "$C_L$", "#9bd75a", 0.5 * DENSITY * REFERENCE_SPEED**2 * CHORD * SPAN
        ),
    ),
    frames_per_second=45,
)

if __name__ == "__main__":
    main(SCENE, CASE_DIR)
