"""ParaView state of the tandem heaving wings: the wakes, thrust and lift of each wing.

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

RUN = "in_phase"  # folder of solution/

build(
    STATE,
    Scene(slice_normal=None, camera_direction=(-1.0, 1.0, -0.8), camera_up=(0.0, 0.0, 1.0)),
    [
        Chart(
            "Thrust",
            "Thrust coefficient, C_T",
            [
                Series(
                    "Fore wing",
                    "vlm_surface_forces.csv",
                    "force_x",
                    scale=0.008,
                    match=("fore_wing",),
                    match_column="surface",
                ),
                Series(
                    "Hind wing",
                    "vlm_surface_forces.csv",
                    "force_x",
                    scale=0.008,
                    match=("hind_wing",),
                    match_column="surface",
                ),
                Series(
                    "Single wing",
                    "../single/vlm_surface_forces.csv",
                    "force_x",
                    scale=0.008,
                    match=("fore_wing",),
                    match_column="surface",
                ),
            ],
        ),
        Chart(
            "Lift",
            "Lift coefficient, C_L",
            [
                Series(
                    "Fore wing",
                    "vlm_surface_forces.csv",
                    "force_z",
                    scale=0.008,
                    match=("fore_wing",),
                    match_column="surface",
                ),
                Series(
                    "Hind wing",
                    "vlm_surface_forces.csv",
                    "force_z",
                    scale=0.008,
                    match=("hind_wing",),
                    match_column="surface",
                ),
            ],
        ),
    ],
    run=RUN,
)
