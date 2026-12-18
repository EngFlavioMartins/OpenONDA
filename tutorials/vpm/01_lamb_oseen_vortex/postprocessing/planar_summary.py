"""Conservation and effective viscosity of each planar Lamb--Oseen run.

Reads ``flow_integrals.csv``, ``slab_images.csv`` and the plane fields of every run and writes
``planar_history.csv`` and ``planar_summary.json`` beside them, and ``planar_summary.csv`` for all
runs in ``samples/``. Run it from the case folder, after the RWM aggregation::

    python -m postprocessing.planar_summary

Two exact relations of the unbounded planar flow give the effective viscosity:

  * second moment: d/dt int r^2 omega dA = 4 nu Gamma_total, with the recorded angular impulse
    A_z = -(h/3) int r^2 omega dA; it needs a net circulation, so it applies to the merger only;
  * energy: dE/dt = -nu int omega^2 dA, with E = 1/2 int psi omega dA from the sampled plane.

The kinetic energy and enstrophy columns of ``flow_integrals.csv`` are the free-space integrals of
the single particle layer, without its images; the planar values are those in
``planar_history.csv``, per unit length.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import signal

from postprocessing.output_files import read_pvd_frames, read_surface_frame, write_text
from postprocessing.postprocess import RWM_MEMBER_RE, SAMPLES_DIR, SEPARATION, _metadata

# Mean of ln(r) over a unit square centred on the origin: the self-cell of the stream function
UNIT_SQUARE_MEAN_LOG = 0.5 * math.log(0.5) + 0.25 * math.pi - 1.5


def plane_integrals(path: Path) -> dict[str, float]:
    """Return circulation, enstrophy, energy and peak of one sampled plane, per unit length."""
    frame = read_surface_frame(path)
    vorticity = np.nan_to_num(frame["vorticity_z"])
    dx = float(np.median(np.abs(np.diff(frame["x"], axis=1))))
    dy = float(np.median(np.abs(np.diff(frame["y"], axis=0))))
    ny, nx = vorticity.shape
    radius = np.hypot(*np.meshgrid(np.arange(1 - nx, nx) * dx, np.arange(1 - ny, ny) * dy))
    radius[ny - 1, nx - 1] = math.sqrt(dx * dy) * math.exp(UNIT_SQUARE_MEAN_LOG)
    area = dx * dy
    stream = (
        -signal.fftconvolve(vorticity, np.log(radius), mode="full")[
            ny - 1 : 2 * ny - 1, nx - 1 : 2 * nx - 1
        ]
        * area
        / (2.0 * math.pi)
    )
    return {
        "plane_circulation": float(vorticity.sum() * area),
        "plane_positive_circulation": float(np.clip(vorticity, 0.0, None).sum() * area),
        "plane_enstrophy": float((vorticity**2).sum() * area),
        "plane_kinetic_energy": float(0.5 * (stream * vorticity).sum() * area),
        "plane_peak_vorticity": float(np.abs(vorticity).max()),
    }


def slope(time: np.ndarray, value: np.ndarray) -> float:
    """Return the least-squares slope of ``value`` against ``time``."""
    return float(np.polyfit(time, value, 1)[0]) if len(time) > 1 else float("nan")


def summarize_run(samples_dir: Path, name: str) -> dict:
    """Write the planar history of one run and return its summary."""
    folder = Path(samples_dir) / name
    metadata = _metadata(folder)
    ensemble = metadata["viscous_scheme"] == "rwm" and not RWM_MEMBER_RE.search(name)
    width = metadata["slab_width"]
    viscosity = metadata["kinematic_viscosity"]
    circulations = np.asarray(metadata["circulations"], dtype=float)
    total, absolute = float(circulations.sum()), float(np.abs(circulations).sum())
    integrals = pd.read_csv(folder / "flow_integrals.csv")
    time = integrals["time"].to_numpy(float)
    circulation = integrals["net_vortex_strength_z"].to_numpy(float) / width
    impulse = integrals[["linear_impulse_x", "linear_impulse_y"]].to_numpy(float) / width
    # A single vortex has no partner: its impulse drift is scaled with the nominal pair separation
    separation = (
        SEPARATION if metadata["vortex_separation"] is None else metadata["vortex_separation"]
    )
    impulse_scale = 0.5 * abs(circulations[0]) * separation
    images_folder = Path(samples_dir) / f"{name}_000" if ensemble else folder
    images = pd.read_csv(images_folder / "slab_images.csv")
    summary = {
        "case": name,
        "completed": metadata["completed"],
        "final_time": float(time[-1]),
        "viscous_time": viscosity * float(time[-1]) / metadata["velocity_peak_radius"] ** 2,
        "spacing_ratio": metadata["particle_spacing"] / metadata["velocity_peak_radius"],
        "turbulence_model": metadata["turbulence_model"],
        "n_initial_particles": metadata["n_initial_particles"],
        "n_final_particles": metadata["n_final_particles"],
        "image_shells_max": int(images["image_shells"].max()),
        "summed_images_max": int(images["summed_images"].max()),
        "image_tail_bound_max": float(images["relative_tail_bound"].max()),
        # Relative to the sum of |Gamma|: the net circulation of the dipole is zero
        "circulation_drift": float(np.abs(circulation - circulation[0]).max() / absolute),
        # Relative to the impulse of the dipole, Gamma b0 / 2 in the solver's convention
        "linear_impulse_drift": float(
            np.linalg.norm(impulse - impulse[0], axis=1).max() / impulse_scale
        ),
        "vorticity_divergence_error_max": float(integrals["vorticity_divergence_error"].max()),
        "misalignment_degrees_max": float(integrals["vortex_strength_misalignment_degrees"].max()),
        "second_moment_growth": float("nan"),
        "second_moment_growth_exact": float("nan"),
        "effective_viscosity_ratio_moment": float("nan"),
        "effective_viscosity_ratio_moment_slope": float("nan"),
        "effective_viscosity_ratio_energy": float("nan"),
    }
    if "spectral_plateau_eddy_viscosity" in integrals:
        summary["cusp_plateau_viscosity_ratio_max"] = float(
            integrals["spectral_plateau_eddy_viscosity"].max() / viscosity
        )
    if total != 0.0:
        moment = -3.0 * integrals["angular_impulse_z"].to_numpy(float) / width
        exact = 4.0 * viscosity * total
        summary["second_moment_growth"] = float(moment[-1] - moment[0])
        summary["second_moment_growth_exact"] = exact * float(time[-1] - time[0])
        summary["effective_viscosity_ratio_moment"] = (
            summary["second_moment_growth"] / summary["second_moment_growth_exact"]
        )
        # DVH diffuses in intervals of many steps; the slope does not depend on where the last falls
        summary["effective_viscosity_ratio_moment_slope"] = slope(time, moment) / exact
    index = folder / f"{name}_zq.pvd"
    if index.exists():
        history = pd.DataFrame(
            [{"time": t, **plane_integrals(path)} for t, path in read_pvd_frames(index)]
        )
        history.to_csv(folder / "planar_history.csv", index=False)
        # The energy of an ensemble-mean field is not the mean energy, so RWM has no balance
        if not ensemble and len(history) > 1:
            dissipated = np.trapezoid(history["plane_enstrophy"], history["time"])
            energy = history["plane_kinetic_energy"].to_numpy()
            summary["effective_viscosity_ratio_energy"] = float(
                (energy[0] - energy[-1]) / (viscosity * dissipated)
            )
    write_text(folder / "planar_summary.json", json.dumps(summary, indent=2) + "\n")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples-dir", type=Path, default=SAMPLES_DIR)
    parser.add_argument("--case", help="one folder of samples/ (default: every run)")
    args = parser.parse_args()
    names = (
        [args.case]
        if args.case
        else sorted(
            path.parent.name
            for path in args.samples_dir.glob("*/flow_integrals.csv")
            if not RWM_MEMBER_RE.search(path.parent.name)
        )
    )
    table = pd.DataFrame([summarize_run(args.samples_dir, name) for name in names])
    if not args.case:
        table.to_csv(args.samples_dir / "planar_summary.csv", index=False)
    print(table.T.to_string())


if __name__ == "__main__":
    main()
