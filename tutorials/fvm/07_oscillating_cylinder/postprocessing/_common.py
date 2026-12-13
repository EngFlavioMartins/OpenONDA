"""Paths and force readers of this case."""

import csv
from pathlib import Path

import numpy as np

POSTPROCESSING_DIR = Path(__file__).resolve().parent
CASE_DIR = POSTPROCESSING_DIR.parent
SAMPLES_DIR = CASE_DIR / "samples"


def read_force_history(patch):
    """Return the force-history columns of one patch as arrays."""
    columns = {}
    with (SAMPLES_DIR / "forces_history.csv").open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            if row["patch"] == patch:
                for name, value in row.items():
                    if name != "patch":
                        columns.setdefault(name, []).append(float(value))
    return {name: np.asarray(values) for name, values in columns.items()}
