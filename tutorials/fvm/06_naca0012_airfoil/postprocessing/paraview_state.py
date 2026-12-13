"""ParaView state of the NACA 0012 section: the vorticity on the mid-plane beside the lift and drag coefficients.

Open it from the case folder with ``paraview --state=postprocessing/paraview_state.py``. Set ``RUN`` below (or the environment variable OPENONDA_RUN) to pick a run; left at None it opens the most recent one.
The layout comes from ``tutorials/paraview_case.py``.
"""

import sys
from pathlib import Path

try:
    STATE = Path(__file__).resolve()
except NameError:  # pasted into the Python shell: run it from the case folder
    STATE = Path.cwd().resolve() / "postprocessing" / "paraview_state.py"
sys.path.insert(0, str(STATE.parents[3]))
from paraview_case import Chart, Scene, Series, build  # noqa: E402

RUN = None  # a folder of solution/, as named by the run

build(
    STATE,
    Scene(stls=['geometry/airfoil.stl'], focus=(1.5, 0.0, 0.0), zoom=5.0, colour_percentile=95.0),
    [
        Chart(
            'Force coefficients',
            'Coefficient',
            [
                Series('C_D', 'forces_history.csv', 'drag_coefficient', match=('airfoil',)),
                Series('C_L', 'forces_history.csv', 'lift_coefficient', match=('airfoil',)),
            ],
        ),
    ],
    run=RUN,
)
