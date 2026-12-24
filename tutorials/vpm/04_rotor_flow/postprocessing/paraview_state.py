"""ParaView state of the model turbine: the blades and their wake, thrust and power coefficients.

Open it from the case folder with ``paraview --state=postprocessing/paraview_state.py``. It shows
the most recent run unless ``RUN`` or the environment variable OPENONDA_RUN names another.
The layout comes from ``tutorials/paraview_case.py``.
"""

import math
from pathlib import Path
import sys

try:
    STATE = Path(__file__).resolve()
except NameError:  # pasted into the Python shell: run it from the case folder
    STATE = Path.cwd().resolve() / "postprocessing" / "paraview_state.py"
sys.path.insert(0, str(STATE.parents[3]))
from paraview_case import Chart, Scene, Series, build

RUN = None  # folder of solution/
FREESTREAM_SPEED = 10.0  # m/s
DISK_FORCE = 0.5 * 1.2 * FREESTREAM_SPEED**2 * math.pi * 0.447**2  # N, air on the rotor disk

build(
    STATE,
    Scene(slice_normal=None, camera_direction=(-1.0, 1.0, -0.8), camera_up=(0.0, 0.0, 1.0)),
    [
        Chart(
            "Thrust",
            "Thrust coefficient, C_T",
            [
                Series("VLM-VPM", "vlm_forces.csv", "force_x", scale=1.0 / DISK_FORCE),
            ],
        ),
        Chart(
            "Power",
            "Power coefficient, C_P",
            [
                Series(
                    "VLM-VPM",
                    "vlm_forces.csv",
                    "rotational_power",
                    scale=1.0 / (DISK_FORCE * FREESTREAM_SPEED),
                ),
            ],
        ),
    ],
    run=RUN,
)
