"""Translation of the dipole beside its exact theory, and the merger beside the experiment.

Run it from the case folder, after ``postprocessing.postprocess``::

    python -m postprocessing.reference_comparison

It writes ``translation.csv`` for each dipole and ``merger.csv`` for each merging run into the
samples folder of the run, and the curves of Cerretelli and Williamson (2003), on the time axis
of the runs, into ``samples/experiment/``.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expi

from postprocessing.run_records import REALIZATION_NAME, SAMPLES_DIR
from setup import (
    CIRCULATION_REYNOLDS_NUMBER,
    CORE_RADIUS,
    GAUSSIAN_CORE_RADIUS,
    PHYSICS_CIRCULATIONS,
    SEPARATION,
    TUTORIAL_DIR,
)

REFERENCE_DIR = TUTORIAL_DIR / "reference_data"
CIRCULATION = PHYSICS_CIRCULATIONS["dipole"][0]  # m^2/s
KINEMATIC_VISCOSITY = CIRCULATION / CIRCULATION_REYNOLDS_NUMBER  # m^2/s
# nu t / b0^2 per second in the experiment, from its last measurement
EXPERIMENT_VISCOUS_RATE = 0.04744 / 33.6


def dipole_distance(time: np.ndarray) -> np.ndarray:
    """Return the distance in m that two infinite Lamb-Oseen vortices at fixed spacing travel.

    Each moves with the speed Gamma / (2 pi b0) (1 - exp(-b0^2 / (4 nu t'))) of the other, where
    t' is the time since the vortices were points.
    """
    decay_time = SEPARATION**2 / (4.0 * KINEMATIC_VISCOSITY)
    start = GAUSSIAN_CORE_RADIUS**2 / (4.0 * KINEMATIC_VISCOSITY)

    def lost(age: np.ndarray | float) -> np.ndarray:
        return age * np.exp(-decay_time / age) + decay_time * expi(-decay_time / age)

    point_speed = CIRCULATION / (2.0 * np.pi * SEPARATION)
    return point_speed * (time - lost(time + start) + lost(start))


def translation(features: pd.DataFrame) -> pd.DataFrame:
    """Return the distance travelled by the middle of a dipole and that of the theory, in m."""
    x = 0.5 * (features["vortex_centre_0_x"] + features["vortex_centre_1_x"])
    y = 0.5 * (features["vortex_centre_0_y"] + features["vortex_centre_1_y"])
    return pd.DataFrame(
        {
            "time": features["time"],
            "distance": np.hypot(x - x[0], y - y[0]),
            "exact_distance": dipole_distance(features["time"].to_numpy()),
        }
    )


def merger(features: pd.DataFrame) -> pd.DataFrame:
    """Return the turned angle, the squared core radius and the separation of a merging pair."""
    angle = features["angle_radians"].to_numpy(copy=True)
    known = np.isfinite(angle)
    # The line through the centres has no direction, so its angle repeats after pi
    angle[known] = 0.5 * np.unwrap(2.0 * angle[known])
    return pd.DataFrame(
        {
            "time": features["time"],
            "viscous_time": KINEMATIC_VISCOSITY * features["time"] / CORE_RADIUS**2,
            "orientation_degrees": np.degrees(angle - angle[0]),
            "core_area_ratio": (features["mean_core_radius"] / SEPARATION) ** 2,
            "separation_ratio": features["vortex_separation"] / SEPARATION,
        }
    )


def experiment() -> dict[str, pd.DataFrame]:
    """Return the measured curves, by quantity, on the time axis of the runs."""
    curves = {}
    for quantity, file_name, rate in (
        ("orientation_degrees", "theta_vs_tau.csv", 1.0),
        ("core_area_ratio", "a2_over_b02.csv", 1.0),
        ("separation_ratio", "b_over_b0_time.csv", EXPERIMENT_VISCOUS_RATE),
    ):
        table = pd.read_csv(REFERENCE_DIR / file_name, names=["viscous_time", quantity])
        time = table.pop("viscous_time") * rate * SEPARATION**2 / KINEMATIC_VISCOSITY
        table.insert(0, "time", time)
        table.insert(1, "viscous_time", KINEMATIC_VISCOSITY * time / CORE_RADIUS**2)
        curves[quantity] = table
    return curves


def main() -> None:
    """Read the command line and write the comparison of every analysed run."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--samples-dir", type=Path, default=SAMPLES_DIR)
    samples_dir = parser.parse_args().samples_dir
    folder = samples_dir / "experiment"
    folder.mkdir(parents=True, exist_ok=True)
    for quantity, table in experiment().items():
        table.to_csv(folder / f"{quantity}.csv", index=False)
    for path in sorted(samples_dir.glob("*/field_diagnostics.csv")):
        features = pd.read_csv(path)
        if REALIZATION_NAME.search(path.parent.name):
            continue
        if path.parent.name.startswith("dipole"):
            translation(features).to_csv(path.with_name("translation.csv"), index=False)
        else:
            merger(features).to_csv(path.with_name("merger.csv"), index=False)


if __name__ == "__main__":
    main()
