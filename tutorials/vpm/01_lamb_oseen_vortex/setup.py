#!/usr/bin/env python3
"""Run a planar dipole or merging pair of Lamb-Oseen vortices.

One particle layer between two free-slip planes one spacing apart is an infinite, straight
vortex pair. Examples, from this folder::

    python setup.py dipole dvh
    python setup.py merging gbd --turbulence dns
    python setup.py merging cs --spacing-ratio 0.3

``python -m rwm_ensemble CASE`` runs an ensemble of independent random walks.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Any

from openonda.core.file_output import append_csv_rows
from openonda.core.sampling import Sampler
import openonda.vpm as vpm

from initial_conditions import TriangularPrismDistribution, VortexFilament

TUTORIAL_DIR = Path(__file__).resolve().parent

# Vortex pair
PHYSICS_CIRCULATIONS = {  # m^2/s, of the upper and the lower vortex
    "dipole": (+1.0, -1.0),
    "merging": (+1.0, +1.0),
}
CIRCULATION_REYNOLDS_NUMBER = 530.0  # |Gamma| / nu
SEPARATION = 1.0  # m, between the two centres
CORE_RADIUS = 0.125  # m, initial radius a_c0 of the largest swirl velocity
BETA_RMAX = 1.12  # that radius over the Gaussian radius of a Lamb-Oseen vortex
GAUSSIAN_CORE_RADIUS = CORE_RADIUS / BETA_RMAX  # m, where the vorticity has fallen to 1/e
INITIAL_STRENGTH_CUTOFF = 1e-4  # weakest initial particle over the strongest

# Particles
SPACING_RATIO = 0.60  # h / a_c0
CORE_RADIUS_RATIO = 1.2  # sigma / h, also of the particles that DVH and GBD create
GRID_PADDING = 5  # DVH and GBD lattice cells beyond the domain; DVH needs its support radius, 4
VISCOUS_SCHEMES = ("cs", "rwm", "dvh", "gbd")
FAST_SUMMATION_SCHEMES = ("dvh", "gbd")  # their particle number grows with the vortices
TURBULENCE_MODELS = {
    "cusp": vpm.TurbulenceConfig.spectral_cusp,
    "dns": vpm.TurbulenceConfig.dns,
}

# Time and output
TIME_STEP_SIZE = 0.291 / 9.0  # s
TOTAL_TIME = 103.0 * 0.291  # s
SAMPLE_INTERVAL_STEPS = {
    "dipole": 18,
    "merging": 6,  # resolves the rapid end, when the two vorticity peaks collapse into one
}
BACKUP_INTERVAL_STEPS = 90
FIELD_SPACING = 0.15 * CORE_RADIUS  # m, of the sampled plane


class SlabImagesSampler(Sampler):
    """Append the image sum of the last induction evaluation to ``slab_images.csv``.

    ``image_shells`` is the number of periods summed on each side and ``summed_images`` the number
    of mirrored layers in the sum. ``relative_tail_bound`` limits the field that is left out after
    all farther layers are added in closed form.
    """

    def write(self, context: Any) -> None:
        """Append one row, or start the file at the first output of a new run."""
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
    """Return the scheme part of a case name, ``gbd_cusp_h060`` for h/a_c0 = 0.60."""
    model = f"_{turbulence}" if scheme == "gbd" else ""
    return f"{scheme}{model}_h{round(100 * spacing_ratio):03d}"


def viscous_config(scheme: str, kinematic_viscosity: float, spacing: float) -> vpm.ViscousConfig:
    """Return the settings of a diffusion scheme for this viscosity (m^2/s) and spacing (m)."""
    if scheme in ("cs", "rwm"):
        return getattr(vpm.ViscousConfig, scheme)(
            kinematic_viscosity=kinematic_viscosity, particle_spacing=spacing
        )
    lattice = {
        "particle_spacing": spacing,
        "padding": GRID_PADDING,
        "kinematic_viscosity": kinematic_viscosity,
        "threshold": 1e-4,
        "threshold_mode": "budget",
        "core_radius_ratio": CORE_RADIUS_RATIO,
    }
    if scheme == "dvh":
        return vpm.ViscousConfig.dvh(**lattice, dvh_support_radius_ratio=4)
    return vpm.ViscousConfig.gbd(**lattice, remeshing_kernel="m4_prime", solenoidal_projection=True)


def induction_config(scheme: str, spacing: float) -> vpm.SlipSlabInduction:
    """Return the induction of one particle layer and its images in the planes z = +-h/2."""
    method = vpm.FMMInduction if scheme in FAST_SUMMATION_SCHEMES else vpm.DirectInduction
    return vpm.SlipSlabInduction(
        method(stretching_scheme="transposed"), z_min=-0.5 * spacing, z_max=0.5 * spacing
    )


def vortex_pair(
    physics: str, kinematic_viscosity: float, spacing: float, half_width: float
) -> tuple[VortexFilament, VortexFilament]:
    """Return the two vortices, on one lattice over the square of this half width (m)."""
    distribution = TriangularPrismDistribution(
        bounds=(
            (-half_width, half_width),
            (-half_width, half_width),
            (0.0, 0.0),  # one layer, midway between the planes
        ),
        spacing=spacing,
        core_radius_ratio=CORE_RADIUS_RATIO,
    )
    upper, lower = (
        VortexFilament(
            kinematic_viscosity=kinematic_viscosity,
            centre=(0.0, y, 0.0),
            circulation=circulation,
            vortex_core_radius=GAUSSIAN_CORE_RADIUS,
            distribution=distribution,
            group_id=group_id,
            tail_minimum_relative_strength=INITIAL_STRENGTH_CUTOFF,
            represented_length=spacing,  # the slab width
        )
        for group_id, (circulation, y) in enumerate(
            zip(PHYSICS_CIRCULATIONS[physics], (0.5 * SEPARATION, -0.5 * SEPARATION), strict=True)
        )
    )
    return upper, lower


def plane_bounds(
    physics: str, kinematic_viscosity: float, initial_half_width: float
) -> tuple[list[float], list[float]]:
    """Return the x and y bounds (m) of the particles and of the sampled plane.

    They hold the vortices at the end of the run: the viscous growth of the cores, and for the
    dipole the distance it travels along x.
    """
    growth = 4.0 * kinematic_viscosity * TOTAL_TIME
    final_core_radius = BETA_RMAX * math.sqrt(GAUSSIAN_CORE_RADIUS**2 + growth)
    travel = 8.0 * SEPARATION if physics == "dipole" else 0.0
    particles = max(
        0.5 * SEPARATION + 4.0 * final_core_radius, initial_half_width + 3.6 * math.sqrt(growth)
    )
    sampled = 0.5 * SEPARATION + 3.0 * final_core_radius
    domain, plane = ([-half, half + travel, -half, half] for half in (particles, sampled))
    return domain, plane


def case_samplers(
    physics: str, viscous: vpm.ViscousConfig, plane: list[float] | None, name: str
) -> vpm.Samplers:
    """Return the samplers of the flow integrals, the image sum and, with ``plane``, the fields."""
    field_steps = SAMPLE_INTERVAL_STEPS[physics]
    integral_steps = field_steps
    if viscous.scheme == "dvh":
        # DVH diffuses once in many steps, and an energy rate must span a whole such interval
        diffusion_steps = math.ceil(viscous.dvh_required_time_step_size() / TIME_STEP_SIZE)
        integral_steps *= math.ceil(diffusion_steps / integral_steps)
    integrals = vpm.EverySteps(integral_steps)
    samplers: list[Sampler] = [
        vpm.FlowIntegralsSampler(schedule=integrals),
        SlabImagesSampler(file_name="slab_images", schedule=integrals),
    ]
    if plane is not None:
        samplers.append(
            vpm.SurfaceSampler(
                point=[0, 0, 0],
                normal=[0, 0, 1],
                bounds=plane,
                spacing=FIELD_SPACING,
                file_name=f"{name}_zq",
                schedule=vpm.EverySteps(field_steps),
            )
        )
    return vpm.Samplers(samples=tuple(samplers))


def run_case(
    physics: str,
    scheme: str,
    *,
    name: str | None = None,
    random_seed: int = 42,
    surfaces: bool = True,
    backup_steps: int = BACKUP_INTERVAL_STEPS,
    compute_device: str = "auto",
    turbulence: str = "cusp",
    spacing_ratio: float = SPACING_RATIO,
    end_time: float = TOTAL_TIME,
) -> None:
    """Run one pair with one viscous scheme.

    Parameters
    ----------
    physics : {"dipole", "merging"}
        Vortex pair.
    scheme : {"cs", "rwm", "dvh", "gbd"}
        Diffusion scheme.
    name : str, optional
        Folder in ``solution/`` and ``samples/``, by default from the settings.
    random_seed : int, default=42
        Seed of the random walk.
    surfaces : bool, default=True
        Whether to sample the velocity and vorticity in the plane of the layer.
    backup_steps : int, optional
        Steps between two backups.
    compute_device : str, default="auto"
        Particle device: ``auto``, ``cuda``, ``vulkan``, ``metal`` or ``cpu``.
    turbulence : {"cusp", "dns"}, default="cusp"
        Closure of a GBD run; the other schemes have none.
    spacing_ratio : float, optional
        Particle spacing over the initial core radius.
    end_time : float, optional
        End of the run in s.
    """
    name = name or f"{physics}_{case_label(scheme, turbulence, spacing_ratio)}"
    spacing = spacing_ratio * CORE_RADIUS
    kinematic_viscosity = abs(PHYSICS_CIRCULATIONS[physics][0]) / CIRCULATION_REYNOLDS_NUMBER
    viscous = viscous_config(scheme, kinematic_viscosity, spacing)
    initial_half_width = 0.5 * SEPARATION + 7.0 * CORE_RADIUS
    domain, plane = plane_bounds(physics, kinematic_viscosity, initial_half_width)
    # One particle per node of the padded lattice, with 50 % margin
    max_particles = math.ceil(
        1.5
        * ((domain[1] - domain[0]) / spacing + 2 * GRID_PADDING)
        * ((domain[3] - domain[2]) / spacing + 2 * GRID_PADDING)
    )
    case = vpm.VPMCase(
        name=name,
        directory=TUTORIAL_DIR,
        variant=name,
        numerics=vpm.Numerics(
            time_step_size=TIME_STEP_SIZE,
            viscous=viscous,
            # Only GBD has a lattice for the spectral-cusp LES
            turbulence=TURBULENCE_MODELS[turbulence if scheme == "gbd" else "dns"](),
            integrator=vpm.RK2(),
            induction=induction_config(scheme, spacing),
            max_n_particles=max_particles,
            domain_bounds=[*domain, -0.5 * spacing, 0.5 * spacing],
            compute_device=compute_device,
            random_seed=random_seed,
        ),
        initial_conditions=vortex_pair(physics, kinematic_viscosity, spacing, initial_half_width),
        run=vpm.RunPlan(end_time=end_time),
        samplers=case_samplers(physics, viscous, plane if surfaces else None, name),
        backup=vpm.Backup(schedule=vpm.EverySteps(backup_steps)),
    )
    vpm.VPMSolver(case).run()


def main() -> None:
    """Read the command line and run the case it names."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("case", nargs="?", default="dipole", choices=tuple(PHYSICS_CIRCULATIONS))
    parser.add_argument("viscous_scheme", nargs="?", default="cs", choices=VISCOUS_SCHEMES)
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
        help="particle spacing h over the initial core radius a_c0 (default: %(default)s)",
    )
    parser.add_argument("--end-time", type=float, default=TOTAL_TIME, help="end of the run [s]")
    parser.add_argument(
        "--compute-device", default="auto", help="particle device: auto, cuda, vulkan, metal or cpu"
    )
    args = parser.parse_args()
    run_case(
        args.case,
        args.viscous_scheme,
        turbulence=args.turbulence,
        spacing_ratio=args.spacing_ratio,
        end_time=args.end_time,
        compute_device=args.compute_device,
    )


if __name__ == "__main__":
    main()
