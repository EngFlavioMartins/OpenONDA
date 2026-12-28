"""Conservation and effective viscosity of every run.

Reads ``flow_integrals.csv``, ``slab_images.csv`` and the plane fields of each run and writes
``planar_history.csv`` and ``planar_summary.json`` beside them, and ``planar_summary.csv`` for all
runs in ``samples/``. Run it from the case folder, after the averaging of the random walks::

    python -m postprocessing.planar_summary

Two exact relations of the unbounded planar flow give the effective viscosity:

* second moment: d/dt int r^2 omega dA = 4 nu Gamma_total, with the recorded angular impulse
  A_z = -(h/3) int r^2 omega dA. It needs a net circulation, so it applies to the merger only;
* energy: dE/dt = -nu int omega^2 dA, with E = 1/2 int psi omega dA from the sampled plane.

The energy and enstrophy in ``flow_integrals.csv`` are the free-space integrals of the single
particle layer, without its images; the planar values, per unit length, are those in
``planar_history.csv``.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

from openonda.core.vtk_output import read_collection

from postprocessing.run_records import (
    REALIZATION_NAME,
    SAMPLES_DIR,
    SOLUTION_DIR,
    RunSettings,
    grid_spacing,
    read_plane,
    settings_of,
)

# Mean of ln(r) over a unit square about the origin: the stream function of a cell in itself
UNIT_SQUARE_MEAN_LOG = 0.5 * math.log(0.5) + 0.25 * math.pi - 1.5


def plane_integrals(path: Path) -> dict[str, float]:
    """Return circulation, enstrophy, energy and peak of one sampled plane, per unit length."""
    field = read_plane(path)
    vorticity = field["vorticity_z"]
    dx, dy = grid_spacing(field)
    n_x, n_y = vorticity.shape
    radius = np.hypot(
        *np.meshgrid(np.arange(1 - n_x, n_x) * dx, np.arange(1 - n_y, n_y) * dy, indexing="ij")
    )
    radius[n_x - 1, n_y - 1] = math.sqrt(dx * dy) * math.exp(UNIT_SQUARE_MEAN_LOG)
    area = dx * dy
    stream = -signal.fftconvolve(vorticity, np.log(radius), mode="same") * area / (2.0 * math.pi)
    return {
        "plane_circulation": float(vorticity.sum() * area),
        "plane_positive_circulation": float(np.clip(vorticity, 0.0, None).sum() * area),
        "plane_enstrophy": float((vorticity**2).sum() * area),
        "plane_kinetic_energy": float(0.5 * (stream * vorticity).sum() * area),
        "plane_peak_vorticity": float(np.abs(vorticity).max()),
    }


def _conservation(integrals: pd.DataFrame, settings: RunSettings) -> dict[str, float]:
    """Return the drift of the conserved integrals and the largest field errors."""
    circulation = integrals["net_vortex_strength_z"].to_numpy() / settings.slab_width
    impulse = integrals[["linear_impulse_x", "linear_impulse_y"]].to_numpy() / settings.slab_width
    first, second = settings.circulations
    # Impulse of the dipole, Gamma b0 / 2 in the convention of the solver
    impulse_scale = 0.5 * abs(first) * settings.vortex_separation
    return {
        # The net circulation of the dipole is zero, so the sum of the magnitudes is the scale
        "circulation_drift": float(
            np.abs(circulation - circulation[0]).max() / (abs(first) + abs(second))
        ),
        "linear_impulse_drift": float(
            np.linalg.norm(impulse - impulse[0], axis=1).max() / impulse_scale
        ),
        "vorticity_divergence_error_max": float(integrals["vorticity_divergence_error"].max()),
        "misalignment_degrees_max": float(integrals["vortex_strength_misalignment_degrees"].max()),
    }


def _moment_balance(integrals: pd.DataFrame, settings: RunSettings) -> dict[str, float]:
    """Compare the growth of the second moment of the vorticity with 4 nu Gamma_total."""
    exact_rate = 4.0 * settings.kinematic_viscosity * sum(settings.circulations)
    if exact_rate == 0.0:
        growth = exact = ratio = slope_ratio = math.nan
    else:
        time = integrals["time"].to_numpy()
        moment = -3.0 * integrals["angular_impulse_z"].to_numpy() / settings.slab_width
        growth = float(moment[-1] - moment[0])
        exact = float(exact_rate * (time[-1] - time[0]))
        ratio = growth / exact
        # DVH diffuses in intervals of many steps; the slope does not depend on the last of them
        slope_ratio = float(np.polyfit(time, moment, 1)[0]) / exact_rate
    return {
        "second_moment_growth": growth,
        "second_moment_growth_exact": exact,
        "effective_viscosity_ratio_moment": ratio,
        "effective_viscosity_ratio_moment_slope": slope_ratio,
    }


def _energy_balance(history: pd.DataFrame, kinematic_viscosity: float) -> float:
    """Return the lost energy over that lost by the viscosity, both from the sampled planes."""
    energy = history["plane_kinetic_energy"].to_numpy()
    dissipated = np.trapezoid(history["plane_enstrophy"], history["time"])
    return float((energy[0] - energy[-1]) / (kinematic_viscosity * dissipated))


def summarize_run(samples_dir: Path, name: str) -> dict[str, object]:
    """Write the planar history and the summary of one run and return the summary."""
    folder = samples_dir / name
    settings = settings_of(name, SOLUTION_DIR)
    is_ensemble = settings.viscous_scheme == "rwm" and not REALIZATION_NAME.search(name)
    integrals = pd.read_csv(folder / "flow_integrals.csv")
    images_folder = samples_dir / f"{name}_000" if is_ensemble else folder
    images = pd.read_csv(images_folder / "slab_images.csv")
    time = float(integrals["time"].iloc[-1])
    summary: dict[str, object] = {
        "case": name,
        "completed": settings.completed,
        "final_time": time,
        "viscous_time": settings.kinematic_viscosity * time / settings.velocity_peak_radius**2,
        "spacing_ratio": settings.particle_spacing / settings.velocity_peak_radius,
        "turbulence_model": settings.turbulence_model,
        "n_initial_particles": settings.n_initial_particles,
        "n_final_particles": settings.n_final_particles,
        "image_shells_max": int(images["image_shells"].max()),
        "summed_images_max": int(images["summed_images"].max()),
        "image_tail_bound_max": float(images["relative_tail_bound"].max()),
        **_conservation(integrals, settings),
        **_moment_balance(integrals, settings),
        "effective_viscosity_ratio_energy": math.nan,
    }
    if "spectral_plateau_eddy_viscosity" in integrals:
        plateau = float(integrals["spectral_plateau_eddy_viscosity"].max())
        summary["cusp_plateau_viscosity_ratio_max"] = plateau / settings.kinematic_viscosity
    planes = sorted(read_collection(folder / f"{name}_zq.pvd"))
    if planes:
        history = pd.DataFrame(
            [{"time": t, **plane_integrals(folder / file_name)} for t, file_name in planes]
        )
        history.to_csv(folder / "planar_history.csv", index=False)
        # The energy of a mean field is not the mean energy, so an ensemble has no balance
        if not is_ensemble and len(planes) > 1:
            summary["effective_viscosity_ratio_energy"] = _energy_balance(
                history, settings.kinematic_viscosity
            )
    (folder / "planar_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    """Read the command line and summarise the runs it names."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--samples-dir", type=Path, default=SAMPLES_DIR)
    parser.add_argument("--case", help="one folder of samples/ (default: every run)")
    args = parser.parse_args()
    if args.case:
        print(pd.Series(summarize_run(args.samples_dir, args.case)).to_string())
        return
    names = sorted(path.parent.name for path in args.samples_dir.glob("*/flow_integrals.csv"))
    runs = [name for name in names if not REALIZATION_NAME.search(name)]
    table = pd.DataFrame([summarize_run(args.samples_dir, name) for name in runs])
    table.to_csv(args.samples_dir / "planar_summary.csv", index=False)
    print(table.T.to_string())


if __name__ == "__main__":
    main()
