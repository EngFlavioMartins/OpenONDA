"""ParaView state of the vortex-ring interactions: the particles coloured by vorticity beside the kinetic energy and enstrophy.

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

RUN = 'collision_les_cusp'  # a folder of solution/, as named by the run

build(
    STATE,
    Scene(slice_normal=None, vorticity_floor=0.5, camera_direction=(-1.0, 1.0, -0.8), camera_up=(0.0, 0.0, 1.0)),
    [
        Chart(
            'Kinetic energy',
            'Kinetic energy',
            [
                Series('E', 'flow_integrals.csv', 'total_kinetic_energy'),
            ],
        ),
        Chart(
            'Enstrophy',
            'Enstrophy',
            [
                Series('Enstrophy', 'flow_integrals.csv', 'total_enstrophy'),
            ],
        ),
    ],
    run=RUN,
)
