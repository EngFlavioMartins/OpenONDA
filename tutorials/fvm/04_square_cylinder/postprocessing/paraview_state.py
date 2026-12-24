"""ParaView state of the square cylinder: the vortex street, drag and lift coefficients.

Open it from the case folder with ``paraview --state=postprocessing/paraview_state.py``. It shows
the most recent run unless ``RUN`` or the environment variable OPENONDA_RUN names another.
The layout comes from ``tutorials/paraview_case.py``.
"""

from pathlib import Path
import sys

try:
    STATE = Path(__file__).resolve()
except NameError:  # pasted into the Python shell: run it from the case folder
    STATE = Path.cwd().resolve() / "postprocessing" / "paraview_state.py"
sys.path.insert(0, str(STATE.parents[3]))
from paraview_case import Chart, Scene, Series, build

RUN = None  # folder of solution/

build(
    STATE,
    Scene(),
    [
        Chart(
            "Force coefficients",
            "Coefficient",
            [
                Series("C_D", "forces_history.csv", "drag_coefficient", match=("cube",)),
                Series("C_L", "forces_history.csv", "lift_coefficient", match=("cube",)),
            ],
        ),
    ],
    run=RUN,
)
