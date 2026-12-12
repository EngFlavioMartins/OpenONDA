"""ParaView state of the quadcopter in climb: the four rotors and their wakes beside the total thrust and shaft power.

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

RUN = None  # a folder of solution/, as named by the run

build(
    STATE,
    Scene(slice_normal=None, vorticity_floor=50.0, camera_direction=(-1.0, 1.0, 0.4), camera_up=(0.0, 0.0, 1.0)),
    [
        Chart(
            'Thrust',
            'Thrust, T (N)',
            [
                Series('All rotors', 'vlm_forces.csv', 'force_z'),
            ],
        ),
        Chart(
            'Shaft power',
            'Shaft power, P (W)',
            [
                Series('All rotors', 'vlm_forces.csv', 'rotational_power', scale=-1.0),
            ],
        ),
    ],
    run=RUN,
)
