"""ParaView state of the flat plate: the plate and its wake, lift and drag coefficients.

Open it from the case folder with ``paraview --state=postprocessing/paraview_state.py``. It shows
the run ``RUN``, or the one that the environment variable OPENONDA_RUN names.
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

RUN = "exp_moving_aoa12"  # folder of solution/

build(
    STATE,
    Scene(slice_normal=None, camera_direction=(-1.0, 1.0, -0.8), camera_up=(0.0, 0.0, 1.0)),
    [
        Chart(
            "Force coefficients",
            "Coefficient",
            [
                Series("C_L", "vlm_forces.csv", "lift_coefficient"),
                Series("C_D", "vlm_forces.csv", "drag_coefficient"),
            ],
        ),
    ],
    run=RUN,
)
