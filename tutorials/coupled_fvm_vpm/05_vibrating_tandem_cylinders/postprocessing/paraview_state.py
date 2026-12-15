"""ParaView state of the vibrating tandem cylinders (FVM+VPM): both FVM boxes and the shared particle wake beside the drag and lift coefficients of each cylinder.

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
    Scene(),
    [
        Chart(
            "Drag",
            "Drag coefficient, C_D",
            [
                Series("Upstream", "upstream/forces_history.csv", "drag_coefficient"),
                Series("Downstream", "downstream/forces_history.csv", "drag_coefficient"),
            ],
        ),
        Chart(
            "Lift",
            "Lift coefficient, C_L",
            [
                Series("Upstream", "upstream/forces_history.csv", "lift_coefficient"),
                Series("Downstream", "downstream/forces_history.csv", "lift_coefficient"),
            ],
        ),
    ],
    run=RUN,
)
