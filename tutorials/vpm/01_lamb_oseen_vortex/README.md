# Lamb–Oseen vortex pairs: translation and merger

## Problem

A counter-rotating dipole translates under its own induction, and a co-rotating pair orbits, diffuses and merges. Each pair is run with four viscous diffusion schemes: core spreading (CS), random walk (RWM), Diffused Vortex Hydrodynamics (DVH) and grid-based diffusion (GBD). The merger is compared with the experiment of Cerretelli and Williamson (2003).

<p align="center">
  <img src="media/vortex_merging.gif" alt="Two co-rotating Lamb–Oseen vortices merging" width="600">
</p>

## Parameters

| Quantity | Value |
| --- | --- |
| Circulation $\Gamma_0$ | ±1 m²/s; the pair signs select translation or merger |
| Circulation Reynolds number $\lvert\Gamma_0\rvert/\nu$ | 530; $\nu=1/530$ m²/s |
| Initial velocity-peak radius $a_{c,0}$ | 0.125 m |
| Gaussian vorticity radius $a_0=a_{c,0}/1.12$ | 0.1116 m |
| Pair separation $b_0$; column length | 1 m; 5 m |
| Particle spacing $h$; overlap $\sigma/h$ | 0.075 m; 1.2 |
| Step $\Delta t$; duration | 0.03233 s; 29.973 s (927 steps) |

## Geometry and mesh

There is no body. `initial_conditions.py` places the particles on a triangular transverse lattice extruded along $z$ ([particle distributions](../../../docs/user_guide/vpm_cases.md#particle-distributions)), so each vortex is a finite column of length 5 m. DVH and GBD use a lattice over a domain that `setup.py` sizes from the initial support plus a physical spread margin of $3.6\sqrt{4\nu t_{\rm end}}$; their grid padding is additional numerical support.

## Boundary and initial conditions

The particles are in unbounded space. Each vortex starts as a Gaussian column; initial core compensation separates the physical vortex width from the particle smoothing.

## Models and numerics

All schemes use RK2 transport and transposed stretching. CS and RWM use direct induction; DVH and GBD use the treecode ([diffusion models](../../../docs/theory/vpm.md#diffusion-and-les)). GBD runs with the spectral-cusp LES on its lattice, as every other GBD case; at $Re_\Gamma=530$ the vortices are resolved, so the closure should leave them unchanged, which the comparison with the other schemes checks.

RWM uses 28 (`dipole`) and 14 (`merging`) independent realizations. Its Brownian scatter is sampling noise: the post-processing averages signed velocity and vorticity across seeds at each time, then extracts centres, radii and separation from the ensemble-mean field. Its intervals are the 95 % ensemble uncertainty; they measure neither particle spread nor physical turbulence ([RWM methodology](reference_data/rwm_statistical_methodology.md)).

## Run

From this directory:

```bash
./allrun.sh
paraview --state=postprocessing/paraview_state.py
```

The particles run on a GPU (CUDA, Vulkan or Metal) with `compute_device="auto"`, which never falls back to the CPU; without a GPU the run stops with a message.

`./allrun.sh` stops if `solution/` or `samples/` already holds a run; delete it with `./allclean.sh --all`. `./allcontinue.sh` resumes the saved backups. Both end with the post-processing (`python -m postprocessing.postprocess --aggregate-rwm`, then `--extract-fields`): the RWM ensemble mean, then the vortex centres, radii and plane fields in `samples/`. For one case, use `python setup.py dipole cs`; the flows are `dipole` and `merging`, and the methods `cs`, `rwm`, `dvh`, `gbd`. A single RWM run is one realization; `python -m rwm_ensemble dipole --number-of-realizations 16` runs an ensemble.

## Results

The ParaView state shows the vorticity of the four methods side by side for the dipole and the merger. Fields and integrals are in `samples/<case>/`; checkpoints are in `solution/<case>/`. The velocity and vorticity profiles are in the `<case>_zq.pvd` plane fields, the kinetic-energy decay in `flow_integrals.csv`, and the vortex centres, separation, orientation and core radii in `field_diagnostics.csv`; `rwm_convergence.csv` holds the ensemble convergence of the RWM mean.

## Limits

- The vortices are finite columns with unbounded induction, so end effects differ from an infinite two-dimensional vortex.
- Diffusion broadens the columns axially and radially; enlarge the diffusion domains if you change the duration, viscosity or spacing.
- RWM intervals describe Monte Carlo uncertainty, not discretisation error.

## References

| File | Content |
| --- | --- |
| `reference_data/theta_vs_tau.csv` | Orientation angle of the co-rotating pair |
| `reference_data/a2_over_b02.csv` | Squared core radius |
| `reference_data/b_over_b0_time.csv` | Separation at $Re_\Gamma=530$ |

- Cerretelli and Williamson (2003), *J. Fluid Mech.* 475, 41–77, [doi:10.1017/S0022112002002847](https://doi.org/10.1017/S0022112002002847). The curves are digitised; [reference_data/README.md](reference_data/README.md) gives the columns and the time calibration. The reference times are converted to $\nu t/a_{c,0}^2$, with the velocity-peak radius, not the Gaussian radius.
- The RWM sources are listed in the [RWM methodology](reference_data/rwm_statistical_methodology.md).
