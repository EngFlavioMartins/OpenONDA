"""ParaView state of the quadcopter in climb: the rotors and their wakes, total thrust and power.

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
    Scene(slice_normal=None, camera_direction=(-1.0, 1.0, 0.4), camera_up=(0.0, 0.0, 1.0)),
    [
        Chart(
            "Thrust",
            "Thrust, T (N)",
            [
                Series("All rotors", "vlm_forces.csv", "force_z"),
            ],
        ),
        Chart(
            "Shaft power",
            "Shaft power, P (W)",
            [
                Series("All rotors", "vlm_forces.csv", "rotational_power", scale=-1.0),
            ],
        ),
    ],
    run=RUN,
)
