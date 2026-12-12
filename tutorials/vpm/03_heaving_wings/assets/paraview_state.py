"""ParaView state of the tandem heaving wings: the two wings and their particle wake beside the thrust and lift coefficient of each wing.

Open it from the case folder with ``paraview --state=assets/paraview_state.py``. Set ``RUN`` below (or the environment variable OPENONDA_RUN) to pick a run; left at None it opens the most recent one.
The layout comes from ``tutorials/paraview_case.py``.
"""

import sys
from pathlib import Path

try:
    STATE = Path(__file__).resolve()
except NameError:  # pasted into the Python shell: run it from the case folder
    STATE = Path.cwd().resolve() / "assets" / "paraview_state.py"
sys.path.insert(0, str(STATE.parents[3]))
from paraview_case import Chart, Scene, Series, build  # noqa: E402

RUN = 'in_phase'  # a folder of solution/, as named by the run

build(
    STATE,
    Scene(slice_normal=None, vorticity_floor=2.0, camera_direction=(-1.0, 1.0, -0.8), camera_up=(0.0, 0.0, 1.0)),
    [
        Chart(
            'Thrust',
            'Thrust coefficient, C_T',
            [
                Series('Fore wing', 'vlm_surface_forces.csv', 'force_x', scale=0.008, match=('fore_wing',), match_column='surface'),
                Series('Hind wing', 'vlm_surface_forces.csv', 'force_x', scale=0.008, match=('hind_wing',), match_column='surface'),
                Series('Single wing', '../single/vlm_surface_forces.csv', 'force_x', scale=0.008, match=('fore_wing',), match_column='surface'),
            ],
        ),
        Chart(
            'Lift',
            'Lift coefficient, C_L',
            [
                Series('Fore wing', 'vlm_surface_forces.csv', 'force_z', scale=0.008, match=('fore_wing',), match_column='surface'),
                Series('Hind wing', 'vlm_surface_forces.csv', 'force_z', scale=0.008, match=('hind_wing',), match_column='surface'),
            ],
        ),
    ],
    run=RUN,
)
