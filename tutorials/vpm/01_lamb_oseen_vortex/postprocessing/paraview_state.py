"""ParaView state of the Lamb-Oseen vortices: the particles coloured by vorticity beside the kinetic energy and enstrophy.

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

RUN = "merging_gbd_cusp_h060"  # a folder of solution/, as named by the run

build(
    STATE,
    Scene(slice_normal=None),
    [
        Chart(
            "Kinetic energy",
            "Kinetic energy",
            [
                Series("E", "flow_integrals.csv", "total_kinetic_energy"),
            ],
        ),
        Chart(
            "Enstrophy",
            "Enstrophy",
            [
                Series("Enstrophy", "flow_integrals.csv", "total_enstrophy"),
            ],
        ),
    ],
    run=RUN,
)
