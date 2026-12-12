"""ParaView state of the flat plate: the plate and its particle wake beside the lift and drag coefficients.

Open it from the case folder with ``paraview --state=assets/paraview_state.py``. Set ``RUN`` below (or the environment variable OPENONDA_RUN) to pick a run; left at None it opens the most recent one.
The layout comes from ``tutorials/paraview_case.py``.
"""

import sys
from pathlib import Path

try:
    STATE = Path(__file__).resolve()
except NameError:  # pasted into the Python shell: run it from the case folder
    STATE = Path.cwd().resolve() / "assets" / "paraview_state.py"
sys.path.insert(0, str(STATE.parents[3]))
from paraview_case import Chart, Scene, Series, build  # noqa: E402

RUN = 'exp_moving_aoa12'  # a folder of solution/, as named by the run

build(
    STATE,
    Scene(slice_normal=None, vorticity_floor=1.0, camera_direction=(-1.0, 1.0, -0.8), camera_up=(0.0, 0.0, 1.0)),
    [
        Chart(
            'Force coefficients',
            'Coefficient',
            [
                Series('C_L', 'vlm_forces.csv', 'lift_coefficient'),
                Series('C_D', 'vlm_forces.csv', 'drag_coefficient'),
            ],
        ),
    ],
    run=RUN,
)
