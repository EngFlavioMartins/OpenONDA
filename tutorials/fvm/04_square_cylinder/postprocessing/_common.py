"""Paths, published ranges and force readers of this case."""

import argparse
from pathlib import Path

from postprocessing.output_files import read_grouped_csv

import numpy as np

POSTPROCESSING_DIR = Path(__file__).resolve().parent
SCRIPT_DIR = POSTPROCESSING_DIR.parent
SOLUTION_DIR = SCRIPT_DIR / "solution"



def _reference_bands():
    """Range of the published values of each quantity at Re = 100, from
    reference_data/square_cylinder_re100.csv (sources in the README)."""
    table = np.genfromtxt(
        SCRIPT_DIR / "reference_data" / "square_cylinder_re100.csv",
        delimiter=",",
        names=True,
        dtype=None,
        encoding="utf-8",
        usecols=(0, 1),
    )
    return {
        100.0: {
            quantity: (float(table["value"][table["quantity"] == quantity].min()),
                       float(table["value"][table["quantity"] == quantity].max()))
            for quantity in ("drag_coefficient", "strouhal_number")
        }
    }


REFERENCES = _reference_bands()


def build_arg_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--Re", type=float, default=100.0)
    return parser


def load_forces_csv(solution_dir):
    return read_grouped_csv(Path(solution_dir).parent / "samples/forces_history.csv", "patch")


def strouhal_from_lift(t, cl):
    """Lift frequency (Hz) from the upward zero crossings of the last third of the signal.

    The period between crossings, interpolated linearly, resolves the frequency far better than
    an FFT of a record only a few periods long.
    """
    n = len(t)
    if n < 32:
        return None
    t2, cl2 = t[2 * n // 3 :], cl[2 * n // 3 :]
    if np.ptp(cl2) < 1e-6:
        return None
    cl2 = cl2 - cl2.mean()
    up = np.flatnonzero((cl2[:-1] < 0.0) & (cl2[1:] >= 0.0))
    if len(up) < 3:
        return None
    crossing = t2[up] - cl2[up] * (t2[up + 1] - t2[up]) / (cl2[up + 1] - cl2[up])
    return float((len(crossing) - 1) / (crossing[-1] - crossing[0]))
