# Setting up a VPM case

How to build particle fields and run and inspect a vortex-particle case. The model is in [vortex particles and lifting surfaces](../theory/vpm.md).

## Particle distributions

`VPMCase.initial_conditions` holds objects whose `build()` returns a `vpm.VortexParticleSet`: positions, volumes, core radii, strengths $\boldsymbol{\omega}V_p$, viscosity, the nominal spacing and optional `group_id` labels that tag each vortex in diagnostics. The tutorials build theirs in `initial_conditions.py` next to `setup.py`: Gaussian filaments on a triangular lattice for the [Lamb–Oseen vortices](../../tutorials/vpm/01_lamb_oseen_vortex/README.md), and Gaussian rings on a toroidal lattice with Widnall disturbances for the [interacting rings](../../tutorials/vpm/06_vortex_ring_interactions/README.md). Copy one as a template; the [run example](#run-and-inspect) builds a vortex column in a few lines.

Choose $h$ fine enough to resolve the smallest vortex core, and $\sigma/h$ above one so that neighbouring blobs overlap; `core_radius_ratio` in the viscous settings sets it (default 2.5; the recipe for long runs below uses 1.5). Large cores smooth small structures; small cores leave holes between particles. Because the blobs themselves smooth the field, a Gaussian vortex of radius $a$ is sampled with the remaining width $\sqrt{a^2-\sigma^2}$, which needs $a>\sigma$. Refine $h$ and $\sigma$ together and compare physical observables.

## Run and inspect

This example advances a Gaussian vortex column ($\Gamma=1$ m²/s, core radius 0.35 m, $\nu=0.01$ m²/s) by two steps:

```python
import numpy as np

from openonda import vpm

h, a, nu = 0.2, 0.35, 0.01  # particle spacing [m], core radius [m], viscosity [m²/s]


class GaussianColumn:
    """Vortex column of unit circulation along z, sampled on a cubic lattice."""

    def build(self):
        x = np.arange(-1.0, 1.0 + h / 2, h)
        position = np.stack(np.meshgrid(x, x, x, indexing="ij"), axis=-1).reshape(-1, 3)
        n = len(position)
        radius_squared = position[:, 0] ** 2 + position[:, 1] ** 2
        strength = np.zeros((n, 3))
        strength[:, 2] = np.exp(-radius_squared / a**2) / (np.pi * a**2) * h**3  # omega * V
        return vpm.VortexParticleSet(
            position=position,
            velocity=np.zeros((n, 3)),
            vortex_strength=strength,
            core_radius=np.full(n, 1.2 * h),
            particle_volume=np.full(n, h**3),
            kinematic_viscosity=np.full(n, nu),
            spacing=h,
        )


case = vpm.VPMCase(
    name="gaussian_column",
    directory="first-vpm-case",
    numerics=vpm.Numerics(
        time_step_size=0.01,
        compute_device="cpu",
        max_n_particles=5000,
        integrator=vpm.RK2(),
        induction=vpm.DirectInduction(stretching_scheme="transposed"),
        viscous=vpm.ViscousConfig.cs(kinematic_viscosity=nu, particle_spacing=h),
    ),
    initial_conditions=(GaussianColumn(),),
    run=vpm.RunPlan(end_time=0.02),
    output=vpm.Output(schedule=vpm.EverySteps(10)),
    samplers=vpm.Samplers(
        samples=(vpm.FlowIntegralsSampler(schedule=vpm.EverySteps(10)),),
    ),
    backup=vpm.Backup(schedule=vpm.EverySteps(10)),
)
vpm.VPMSolver(case).run()
```

`RunPlan.end_time` is a whole number of time steps, and a resumed run continues to it; see [continuation](continuation.md). Set `max_n_particles` for the largest cloud the run will reach.

Samplers write to `samples/` on an `EverySteps`, `EveryTime` or `FinalOnly` schedule and record the initial state unless `initial=False`. `FlowIntegralsSampler` records the global invariants per unit density: total strength, linear and angular impulse, kinetic energy and enstrophy. `LineSampler` and `SurfaceSampler` record velocity and vorticity on probes, with the same leading columns as the FVM samplers; `include_derivatives=True` adds the velocity gradient. Particle frames `solution/vpm/vpm_{step:06d}.vtu`, listed in `solution/vpm.pvd` for ParaView, follow `Output.schedule`; restart backups `solution/vpm/vpm_{step:06d}.h5` follow `Backup.schedule`. `VPMCase.variant` places both trees below a sub-directory. Logs go to `solution/vpm.log` through the `openonda.vpm` logger, and the run metadata to `solution/vpm_metadata.json`.

The [theory guide](../theory/vpm.md) describes the methods, and [references.bib](../theory/references.bib) lists their literature.
