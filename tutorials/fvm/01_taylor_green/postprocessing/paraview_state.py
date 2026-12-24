"""ParaView state of the Taylor-Green vortex: vorticity, energy and enstrophy with the exact decay.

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
            "Kinetic energy",
            "Kinetic energy",
            [
                Series("OpenONDA", "../solution/history.csv", "total_kinetic_energy"),
                Series("Exact", "../solution/history.csv", "analytic_total_kinetic_energy"),
            ],
        ),
        Chart(
            "Enstrophy",
            "Enstrophy",
            [
                Series("OpenONDA", "../solution/history.csv", "total_enstrophy"),
                Series("Exact", "../solution/history.csv", "analytic_total_enstrophy"),
            ],
        ),
    ],
    run=RUN,
)
