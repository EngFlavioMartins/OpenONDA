"""ParaView state of the Lamb-Oseen vortices: the particles, their separation and enstrophy.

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

RUN = "merging_gbd_cusp_h060"  # folder of solution/

build(
    STATE,
    Scene(slice_normal=None),
    [
        Chart(
            "Separation of the vortices",
            "Separation, b / b0",
            [
                Series("Simulation", "merger.csv", "separation_ratio"),
                Series(
                    "Cerretelli and Williamson (2003)",
                    "../experiment/separation_ratio.csv",
                    "separation_ratio",
                ),
            ],
        ),
        Chart(
            "Enstrophy per unit length",
            "Enstrophy (m^2/s^2)",
            [
                Series("Simulation", "planar_history.csv", "plane_enstrophy"),
            ],
        ),
    ],
    run=RUN,
)
