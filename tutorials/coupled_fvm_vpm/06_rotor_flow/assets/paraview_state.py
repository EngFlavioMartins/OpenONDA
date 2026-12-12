"""ParaView state of the NTNU model turbine (FVM+VPM): the turning blades, the rotor box slice and the particle wake beside the thrust and power coefficients.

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
    Scene(slice_normal=(0.0, 0.0, 1.0), vorticity_floor=20.0, camera_direction=(-1.0, 1.0, -0.8), camera_up=(0.0, 0.0, 1.0)),
    [
        Chart(
            'Thrust',
            'Thrust coefficient, C_T',
            [
                Series('Blades', 'blade_forces.csv', 'drag_coefficient', match=('blade_0', 'blade_1', 'blade_2')),
            ],
        ),
        Chart(
            'Power',
            'Power coefficient, C_P',
            [
                Series('Blades', 'blade_forces.csv', 'rotational_power', scale=0.0026549847338377805, match=('blade_0', 'blade_1', 'blade_2')),
            ],
        ),
    ],
    run=RUN,
)
