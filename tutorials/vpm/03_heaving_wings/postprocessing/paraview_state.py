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
WING_FORCE = 0.5 * 1000.0 * 1.0**2 * 0.25  # N, dynamic pressure of the water on one wing


def wing_curve(label: str, wing: str, column: str, folder: str = "") -> Series:
    """Return the force coefficient of one wing; ``folder`` leads to the samples of another run."""
    return Series(
        label,
        f"{folder}vlm_surface_forces.csv",
        column,
        scale=1.0 / WING_FORCE,
        match=(wing,),
        match_column="surface",
    )


build(
    STATE,
    Scene(slice_normal=None, camera_direction=(-1.0, 1.0, -0.8), camera_up=(0.0, 0.0, 1.0)),
    [
        Chart(
            "Thrust",
            "Thrust coefficient, C_T",
            [
                wing_curve("Fore wing", "fore_wing", "force_x"),
                wing_curve("Hind wing", "hind_wing", "force_x"),
                wing_curve("Single wing", "fore_wing", "force_x", "../single/"),
            ],
        ),
        Chart(
            "Lift",
            "Lift coefficient, C_L",
            [
                wing_curve("Fore wing", "fore_wing", "force_z"),
                wing_curve("Hind wing", "hind_wing", "force_z"),
            ],
        ),
    ],
    run=RUN,
)
