#!/usr/bin/env python3
"""Run a planar Lamb--Oseen dipole or merging pair.

One particle layer between two free-slip planes one spacing apart is an infinite, straight
vortex pair. Examples (from this case directory)::

    python setup.py dipole dvh
    python setup.py merging gbd --turbulence dns
    python setup.py merging cs --spacing-ratio 0.3

Independent RWM ensembles use
``python -m rwm_ensemble CASE``.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np

import openonda.vpm as vpm
from openonda.core.file_output import append_csv_rows
from openonda.core.sampling import Sampler

from initial_conditions import TriangularPrismDistribution, VortexFilament


# Physics (Lamb--Oseen benchmark)

CIRCULATION_REYNOLDS_NUMBER = 530.0  # Re_Gamma = |Gamma|/nu - sets the vortex Reynolds number
BETA_RMAX = 1.12  # r(u_theta,max)/a - velocity-peak radius / Gaussian core radius
CORE_RADIUS = 0.125  # a_c,0 - initial velocity-peak radius [m] (defines the analytic profile)
GAUSSIAN_CORE_RADIUS = CORE_RADIUS / BETA_RMAX  # Gaussian 1/e vorticity radius [m]
SEPARATION = 1.0  # distance between the two vortex centres [m]

# Numerical setup shared by every viscous scheme
SPACING_RATIO = 0.60  # h/a_c,0 - particle spacing / initial velocity-peak radius
CORE_RADIUS_RATIO = 1.2  # sigma/h - particle core radius / spacing, also after regeneration
GRID_PADDING = 5  # DVH/GBD lattice cells beyond the domain; DVH needs its support radius, 4
FIELD_SPACING = 0.15 * CORE_RADIUS  # sampling field resolution for surface output
TIME_STEP_SIZE = 0.291 / 9.0  # dt [s]
TOTAL_TIME = 103.0 * 0.291  # total simulation time [s]
SAMPLE_INTERVAL_TIME = 2.0 * 0.291  # time between field samples [s]
MERGING_SAMPLE_INTERVAL_STEPS = 6  # resolve the rapid final collapse of the two vorticity peaks
BACKUP_INTERVAL_TIME = 10.0 * 0.291  # time between snapshots [s]
INITIAL_STRENGTH_CUTOFF = 1e-4  # minimum initial strength relative to the peak

ALL_VISCOUS_SCHEMES = ("cs", "rwm", "dvh", "gbd")
TURBULENCE_MODELS = {
    "cusp": vpm.TurbulenceConfig.spectral_cusp,
    "dns": vpm.TurbulenceConfig.dns,
}
RWM_ENSEMBLE_SIZE = 10

# Backend selection is independent of the stretching formulation.
STRETCHING_SCHEME = "transposed"  # "direct", "mixed", or "transposed"

COMPUTE_METHOD = {
    "cs": "direct",
    "rwm": "direct",
    "dvh": "fmm",
    "gbd": "fmm",
}

# Physical case definitions
PHYSICS_CIRCULATIONS = {
    "dipole": (+1.0, -1.0),
    "merging": (+1.0, +1.0),
}


TUTORIAL_DIR = Path(__file__).resolve().parent


class SlabImagesSampler(Sampler):
    """Append the image sum of the last induction evaluation to ``slab_images.csv``.

    ``image_shells`` is the number K of periods summed on each side, ``summed_images`` the
    number of mirrored layers in the sum, and the bound is that of the omitted field after
    the closed-form completion of all farther layers.
    """

    def write(self, context) -> None:
        tail = context.solver.induction.last_tail
        if tail is None:
            return
        path = context.output_directory / f"{self.name}.csv"
        if not context.continuing_output:
            path.unlink(missing_ok=True)
        row = {
            "time": context.solver.time,
            "image_shells": tail["shell"],
            "summed_images": tail["mesh"]["finite_images"],
            "relative_tail_bound": tail["relative"],
        }
        append_csv_rows(path, tuple(row), [tuple(row.values())])


def case_label(scheme: str, turbulence: str = "cusp", spacing_ratio: float = SPACING_RATIO) -> str:
    """Return the scheme part of a case name, e.g. ``gbd_cusp_h060`` for h/a_c,0 = 0.60."""
    model = f"_{turbulence}" if scheme == "gbd" else ""
    return f"{scheme}{model}_h{round(100 * spacing_ratio):03d}"


def viscous_config(scheme: str, kinematic_viscosity: float, spacing: float) -> vpm.ViscousConfig:
    return {
        "cs": vpm.ViscousConfig.cs(
            kinematic_viscosity=kinematic_viscosity,
            particle_spacing=spacing,
        ),
        "rwm": vpm.ViscousConfig.rwm(
            kinematic_viscosity=kinematic_viscosity,
            particle_spacing=spacing,
        ),
        "dvh": vpm.ViscousConfig.dvh(
            particle_spacing=spacing,
            padding=GRID_PADDING,
            kinematic_viscosity=kinematic_viscosity,
            dvh_support_radius_ratio=4,
            threshold=1e-4,
            threshold_mode="budget",
            core_radius_ratio=CORE_RADIUS_RATIO,
        ),
        "gbd": vpm.ViscousConfig.gbd(
            particle_spacing=spacing,
            padding=GRID_PADDING,
            kinematic_viscosity=kinematic_viscosity,
            threshold=1e-4,
            threshold_mode="budget",
            core_radius_ratio=CORE_RADIUS_RATIO,
            remeshing_kernel="m4_prime",
            solenoidal_projection=True,
        ),
    }[scheme]


def induction_config(scheme: str, spacing: float):
    """Return the induction of one particle layer and its images in the planes z = +-h/2."""
    methods = {"direct": vpm.DirectInduction, "fmm": vpm.FMMInduction}
    return vpm.SlipSlabInduction(
        methods[COMPUTE_METHOD[scheme]](stretching_scheme=STRETCHING_SCHEME),
        z_min=-0.5 * spacing,
        z_max=0.5 * spacing,
    )


def _initial_conditions(physics: str, kinematic_viscosity: float, spacing: float):
    """Build the shared initial-condition descriptions and their geometry."""
    circulations = PHYSICS_CIRCULATIONS[physics]
    y_positions = (SEPARATION / 2, -SEPARATION / 2)
    initial_half_width = max(abs(y) for y in y_positions) + 7.0 * CORE_RADIUS
    distribution = TriangularPrismDistribution(
        bounds=(
            (-initial_half_width, initial_half_width),
            (-initial_half_width, initial_half_width),
            (0.0, 0.0),  # one layer, midway between the planes
        ),
        spacing=spacing,
        core_radius_ratio=CORE_RADIUS_RATIO,
    )
    conditions = tuple(
        VortexFilament(
            kinematic_viscosity=kinematic_viscosity,
            centre=(0.0, y_position, 0.0),
            circulation=circulation,
            vortex_core_radius=GAUSSIAN_CORE_RADIUS,
            distribution=distribution,
            group_id=group_id,
            tail_minimum_relative_strength=INITIAL_STRENGTH_CUTOFF,
            represented_length=spacing,  # the slab width
        )
        for group_id, (circulation, y_position) in enumerate(
            zip(circulations, y_positions, strict=True)
        )
    )
    return conditions, y_positions, initial_half_width


def run_case(
    physics: str,
    scheme: str,
    *,
    name: str | None = None,
    random_seed: int = 42,
    surfaces: bool = True,
    backup_steps: int | None = None,
    compute_device: str = "auto",
    turbulence: str = "cusp",
    spacing_ratio: float = SPACING_RATIO,
    end_time: float = TOTAL_TIME,
) -> None:
    """Run one pair with one viscous scheme; ``turbulence`` applies to GBD only."""
    case_name = name or f"{physics}_{case_label(scheme, turbulence, spacing_ratio)}"
    # Derived physical quantities
    spacing = spacing_ratio * CORE_RADIUS
    field_spacing = FIELD_SPACING
    circulations = PHYSICS_CIRCULATIONS[physics]
    circulation = abs(circulations[0])
    kinematic_viscosity = circulation / CIRCULATION_REYNOLDS_NUMBER  # nu = |Gamma|/Re_Gamma
    viscous = viscous_config(scheme, kinematic_viscosity, spacing)

    # Time stepping
    sample_steps = round(SAMPLE_INTERVAL_TIME / TIME_STEP_SIZE)
    if backup_steps is None:
        backup_steps = round(BACKUP_INTERVAL_TIME / TIME_STEP_SIZE)
    field_interval_steps = MERGING_SAMPLE_INTERVAL_STEPS if physics == "merging" else sample_steps

    # Initial vortex geometry
    initial_conditions, y_positions, initial_half_width = _initial_conditions(
        physics, kinematic_viscosity, spacing
    )
    # Domain sizing (must contain vortex at t=end_time)
    final_core_radius = BETA_RMAX * np.sqrt(
        GAUSSIAN_CORE_RADIUS**2 + 4.0 * kinematic_viscosity * TOTAL_TIME
    )
    padding = 4.0 * final_core_radius  # extra room for dipole/merging spread
    lateral_half_width = max(abs(y) for y in y_positions) + padding
    diffusion_padding = 3.6 * np.sqrt(4.0 * kinematic_viscosity * TOTAL_TIME)
    lateral_half_width = max(lateral_half_width, initial_half_width + diffusion_padding)
    field_padding = 3.0 * final_core_radius
    field_lateral_half_width = max(abs(y) for y in y_positions) + field_padding
    downstream_length = (
        8.0 * SEPARATION if physics == "dipole" else 0.0
    )  # dipole advects downstream

    domain_bounds = [
        -lateral_half_width,
        lateral_half_width + downstream_length,
        -lateral_half_width,
        lateral_half_width,
        -0.5 * spacing,
        0.5 * spacing,
    ]
    # One particle per node of the padded lattice, with 50 % margin
    max_particles = math.ceil(
        1.5
        * ((domain_bounds[1] - domain_bounds[0]) / spacing + 2 * GRID_PADDING)
        * ((domain_bounds[3] - domain_bounds[2]) / spacing + 2 * GRID_PADDING)
    )
    field_bounds = [
        -field_lateral_half_width,
        field_lateral_half_width + downstream_length,
        -field_lateral_half_width,
        field_lateral_half_width,
    ]
    # Field samplers
    integral_interval_steps = field_interval_steps
    if scheme == "dvh":
        diffusion_steps = math.ceil(viscous.dvh_required_time_step_size() / TIME_STEP_SIZE)
        # Energy-rate samples span a complete DVH diffusion interval.
        integral_interval_steps *= math.ceil(diffusion_steps / integral_interval_steps)
    samplers = [
        vpm.FlowIntegralsSampler(schedule=vpm.EverySteps(integral_interval_steps)),
        SlabImagesSampler(
            file_name="slab_images", schedule=vpm.EverySteps(integral_interval_steps)
        ),
    ]
    if surfaces:
        samplers.append(
            vpm.SurfaceSampler(
                point=[0, 0, 0],
                normal=[0, 0, 1],
                bounds=field_bounds,
                spacing=field_spacing,
                file_name=f"{case_name}_zq",
                schedule=vpm.EverySteps(field_interval_steps),
            )
        )

    case = vpm.VPMCase(
        name=case_name,
        directory=TUTORIAL_DIR,
        variant=case_name,
        numerics=vpm.Numerics(
            time_step_size=TIME_STEP_SIZE,
            viscous=viscous,
            # Only GBD has a lattice for the spectral-cusp LES; the other schemes have no closure
            turbulence=TURBULENCE_MODELS[turbulence if scheme == "gbd" else "dns"](),
            integrator=vpm.RK2(),
            induction=induction_config(scheme, spacing),
            max_n_particles=max_particles,
            domain_bounds=domain_bounds,
            compute_device=compute_device,
            random_seed=random_seed,
        ),
        initial_conditions=initial_conditions,
        run=vpm.RunPlan(end_time=end_time),
        samplers=vpm.Samplers(samples=tuple(samplers)),
        backup=vpm.Backup(schedule=vpm.EverySteps(backup_steps)),
    )

    solver = vpm.VPMSolver(case)
    solver.run()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", nargs="?", default="dipole", choices=tuple(PHYSICS_CIRCULATIONS))
    parser.add_argument("viscous_scheme", nargs="?", default="cs", choices=ALL_VISCOUS_SCHEMES)
    parser.add_argument(
        "--turbulence",
        default="cusp",
        choices=tuple(TURBULENCE_MODELS),
        help="closure of the GBD runs: spectral-cusp LES or none (default: %(default)s)",
    )
    parser.add_argument(
        "--spacing-ratio",
        type=float,
        default=SPACING_RATIO,
        help="particle spacing h over the initial core radius a_c,0 (default: %(default)s)",
    )
    args = parser.parse_args()
    run_case(
        args.case,
        args.viscous_scheme,
        turbulence=args.turbulence,
        spacing_ratio=args.spacing_ratio,
    )
