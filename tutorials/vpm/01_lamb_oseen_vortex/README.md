# Lamb–Oseen vortex pairs: translation and merger

## Problem

Two infinite, straight vortices form a planar pair: a counter-rotating dipole translates under its own induction, while a co-rotating pair orbits, diffuses and merges. Each pair is run with four viscous diffusion schemes: core spreading (CS), random walk (RWM), Diffused Vortex Hydrodynamics (DVH) and grid-based diffusion (GBD). The distance that the dipole travels is compared with that of two exact Lamb–Oseen vortices, the merger with the experiment of Cerretelli and Williamson (2003).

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
| Pair separation $b_0$ | 1 m |
| Particle spacing $h/a_{c,0}$; overlap $\sigma/h$ | 0.6 (refined to 0.3 and 0.15); 1.2 |
| Slab width between the slip planes | $h$, one particle layer |
| Step $\Delta t$; duration | 0.03233 s; 29.973 s (927 steps) |

## Geometry and mesh

There is no body. `initial_conditions.py` places one particle layer at $z=0$ on a triangular lattice ([particle distributions](../../../docs/user_guide/vpm_cases.md#particle-distributions)). DVH and GBD use a lattice over a domain that `setup.py` sizes from the initial support plus a physical spread margin of $3.6\sqrt{4\nu t_{\rm end}}$; their grid padding is additional numerical support.

## Boundary and initial conditions

The layer lies between two free-slip planes at $z=\pm h/2$. The images of the layer in both planes make each vortex an infinite, straight column, so the flow is planar and unbounded in $x$ and $y$. `vpm.SlipSlabInduction` sums the nearest images and adds all farther ones in closed form. Each vortex starts as a Gaussian column; initial core compensation separates the physical vortex width from the particle smoothing.

## Models and numerics

All schemes use RK2 transport and transposed stretching. CS and RWM use direct induction; DVH and GBD use the FMM ([diffusion models](../../../docs/theory/vpm.md#diffusion-and-les)). GBD projects its lattice vorticity onto a divergence-free field. It runs with the spectral-cusp LES, as every other GBD case, and without a closure (`--turbulence dns`); at $Re_\Gamma=530$ the vortices are resolved, so the closure should leave them unchanged; the two GBD runs show whether it does.

RWM uses 28 (`dipole`) and 14 (`merging`) independent realizations. Its Brownian scatter is sampling noise: the post-processing averages signed velocity and vorticity across seeds at each time, then extracts centres, radii and separation from the ensemble-mean field. Its intervals are the 95 % ensemble uncertainty; they measure neither particle spread nor physical turbulence ([RWM methodology](reference_data/rwm_statistical_methodology.md)).

## Run

From this directory:

```bash
./allrun.sh
paraview --state=postprocessing/paraview_state.py
```

The particles run on a GPU (CUDA, Vulkan or Metal) with `compute_device="auto"`, which never falls back to the CPU; without a GPU the run stops with a message. `python setup.py dipole cs --compute-device cpu` uses the CPU.

`./allrun.sh` stops if `solution/` or `samples/` already holds a run; delete it with `./allclean.sh --all`. `./allcontinue.sh` resumes the saved backups. Both end with the post-processing:

| Command | Result in `samples/` |
| --- | --- |
| `python -m postprocessing.postprocess --aggregate-rwm` | mean field of the random walks, its vortex features and their intervals |
| `python -m postprocessing.postprocess --extract-fields` | vortex centres, separation, radii and orientation of the other runs |
| `python -m postprocessing.reference_comparison` | travelled distance beside the theory, merger beside the experiment |
| `python -m postprocessing.planar_summary` | images, conservation and effective viscosity of every run |

For one case, use `python setup.py dipole cs`; the flows are `dipole` and `merging`, and the methods `cs`, `rwm`, `dvh`, `gbd`. `--spacing-ratio` sets $h/a_{c,0}$ and `--turbulence` the GBD closure; both are in the case name, as in `merging_gbd_cusp_h060`. A single RWM run is one realization; `python -m rwm_ensemble dipole --number-of-realizations 16` runs an ensemble.

## Results

The ParaView state shows the particles of one run, by default the merger with GBD and the LES, beside its separation, with the measured one, and its enstrophy; the environment variable `OPENONDA_RUN` names another run. Fields and integrals are in `samples/<case>/`; checkpoints are in `solution/<case>/`. The velocity and vorticity profiles are in the `<case>_zq.pvd` plane fields, the kinetic energy, enstrophy and circulation per unit length in `planar_history.csv`, and the vortex centres, separation, orientation and core radii in `field_diagnostics.csv`. `translation.csv` holds the distance that a dipole travels and the exact one; `merger.csv` the turned angle, squared core radius and separation of a merging pair, as the measured curves in `samples/experiment/`. `rwm_convergence.csv` holds the ensemble convergence of the RWM mean.

`planar_summary.csv` compares all runs: the images summed, the drift of circulation and linear impulse, the vorticity divergence error, and the effective viscosity over $\nu$ from two exact relations of the planar flow:

- second moment, for the merger: $\frac{d}{dt}\int r^2\omega\,dA=4\nu\Gamma_{\rm total}$;
- energy, for both pairs: $\frac{dE}{dt}=-\nu\int\omega^2\,dA$.

## Limits

- The flow is planar: it has no axial variation and no vortex stretching, so it does not test three-dimensional instability.
- The kinetic energy and enstrophy in `flow_integrals.csv` are those of the single particle layer in free space, without its images; use `planar_history.csv`.
- Diffusion broadens the vortices; enlarge the diffusion domains if you change the duration, viscosity or spacing.
- RWM intervals describe Monte Carlo uncertainty, not discretisation error.

## References

| File | Content |
| --- | --- |
| `reference_data/theta_vs_tau.csv` | Orientation angle of the co-rotating pair |
| `reference_data/a2_over_b02.csv` | Squared core radius |
| `reference_data/b_over_b0_time.csv` | Separation at $Re_\Gamma=530$ |

- Cerretelli and Williamson (2003), *J. Fluid Mech.* 475, 41–77, [doi:10.1017/S0022112002002847](https://doi.org/10.1017/S0022112002002847). The curves are digitised; [reference_data/README.md](reference_data/README.md) gives the columns and the time calibration. The reference times are converted to $\nu t/a_{c,0}^2$, with the velocity-peak radius, not the Gaussian radius.
- The RWM sources are listed in the [RWM methodology](reference_data/rwm_statistical_methodology.md).
