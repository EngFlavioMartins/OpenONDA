"""Vortex features of every run, and the mean of the random-walk runs.

Run it from the case folder::

    python -m postprocessing.postprocess --aggregate-rwm    # mean field of the random walks
    python -m postprocessing.postprocess --extract-fields   # features of the other runs

Both write ``field_diagnostics.csv`` with the centres, separation, core radii and orientation of
the vortices into the samples folder of the run.
"""

import argparse
from pathlib import Path

import pandas as pd

from openonda.core.vtk_output import read_collection

from postprocessing.random_walk_mean import average_runs
from postprocessing.run_records import SAMPLES_DIR, SOLUTION_DIR, read_plane
from postprocessing.vortex_features import PairTracker
from setup import PHYSICS_CIRCULATIONS


def extract_features(folder: Path) -> None:
    """Write the vortex features of one run from its sampled planes."""
    tracker = PairTracker(folder.name.split("_", 1)[0])
    rows = [
        tracker.advance(read_plane(folder / name), time, int(Path(name).stem.rsplit("_", 1)[1]))
        for time, name in sorted(read_collection(folder / f"{folder.name}_zq.pvd"))
    ]
    pd.DataFrame(rows).to_csv(folder / "field_diagnostics.csv", index=False, na_rep="nan")
    print(f"  {folder.name}: {len(rows)} planes")


def main() -> None:
    """Read the command line and analyse the runs it names."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--extract-fields", action="store_true")
    parser.add_argument("--aggregate-rwm", action="store_true")
    parser.add_argument("--samples-dir", type=Path, default=SAMPLES_DIR)
    parser.add_argument("--case", choices=tuple(PHYSICS_CIRCULATIONS), help="default: both pairs")
    args = parser.parse_args()
    pairs = (args.case,) if args.case else tuple(PHYSICS_CIRCULATIONS)
    if args.aggregate_rwm:
        for pair in pairs:
            average_runs(SOLUTION_DIR, args.samples_dir, pair)
    if args.extract_fields:
        for folder in sorted(args.samples_dir.iterdir()):
            planes = folder / f"{folder.name}_zq.pvd"
            if folder.name.startswith(pairs) and "_rwm_" not in folder.name and planes.exists():
                extract_features(folder)


if __name__ == "__main__":
    main()
