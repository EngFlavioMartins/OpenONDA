# Lamb–Oseen vortex pairs: translation and merger

Compare core spreading (CS), random walk (RWM), Diffused Vortex Hydrodynamics (DVH) and grid-based diffusion (GBD) for a counter-rotating dipole and a co-rotating pair. See [particle distributions](../../../docs/vpm.md#particle-distributions) and [diffusion models](../../../docs/vpm.md#diffusion-and-les).

| Quantity | Value |
| --- | --- |
| Scalar circulation $\Gamma_0$ | ±1 m²/s; pair signs select translation or merger. |
| Circulation Reynolds number $\lvert\Gamma_0\rvert/\nu$ | 530; $\nu=1/530$ m²/s. |
| Initial velocity-peak radius $a_{c,0}$ | 0.125 m. |
| Gaussian vorticity radius $a_0=a_{c,0}/1.12$ | 0.1116 m. |
| Pair separation $b_0$; column length | 1 m; 5 m. |
| Particle spacing $h$; overlap $\sigma/h$ | 0.075 m; 1.2. |
| Step $\Delta t$; duration | 0.03233 s; 29.973 s (927 steps). |

## Physics and numerical model

The inputs are at the top of [setup.py](setup.py). The particles form a triangular transverse lattice extruded along $z$. Initial core compensation separates physical vortex width from particle smoothing. RK2 and transposed stretching are common to all methods. CS/RWM use direct induction; DVH/GBD use treecode. GBD runs with the [spectral-cusp LES](../../../docs/vpm.md#diffusion-and-les) on its lattice, as every other GBD case; at $Re_\Gamma=530$ the vortices are resolved, so the closure should leave them unchanged, which the comparison with the other schemes checks. These are finite columns with unbounded induction, so end effects differ from an infinite two-dimensional vortex.

The dipole tests mutual translation; the co-rotating pair tests separation, orientation and merger against the data of Cerretelli and Williamson (2003), *J. Fluid Mech.* 475, 41–77, [doi:10.1017/S0022112002002847](https://doi.org/10.1017/S0022112002002847), digitised into `assets/references/theta_vs_tau.csv` (orientation angle), `assets/references/a2_over_b02.csv` (squared core radius) and `assets/references/b_over_b0_time.csv` (separation at $Re_\Gamma=530$); [their README](assets/references/README.md) gives the columns and the time calibration. The reference times are converted to $\nu t/a_{c,0}^2$; this radius differs from the Gaussian radius above.

RWM uses 28 (`dipole`) and 14 (`merging`) independent realizations. Features are extracted from the ensemble-mean field; its intervals describe Monte Carlo uncertainty. See the short [RWM methodology](assets/references/rwm_statistical_methodology.md).

## Run

Run commands from this directory.

```bash
./allrun.sh
```

The particles run on a GPU (CUDA, Vulkan or Metal) with `compute_device="auto"`, which never falls back to the CPU; without a GPU the run stops with a message.

`./allrun.sh` stops if `solution/` or `samples/` already holds a run; delete it with `./allclean.sh --all`. `./allcontinue.sh` resumes the saved backups. Both end with the post-processing (`python -m assets.postprocess --aggregate-rwm`, then `--extract-fields`): the RWM ensemble mean, then the vortex centres, radii and plane fields in `samples/`. For one case, use `python setup.py dipole cs`; physical choices are `dipole` and `merging`, and methods are `cs`, `rwm`, `dvh`, `gbd`. A single RWM run is one realization; use `python -m assets.rwm_ensemble dipole --number-of-realizations 16` for the ensemble comparison.

## Results

`paraview --state=assets/paraview_state.py` shows the vorticity of the four methods side by side for the dipole and the merger. Fields and integrals are in `samples/<case>/`; checkpoints are in `solution/<case>/`. The velocity and vorticity profiles are in the `<case>_zq.pvd` plane fields, the kinetic-energy decay in `flow_integrals.csv`, and the vortex centres, separation, orientation and core radii of the dipole and the merger in `field_diagnostics.csv`; `rwm_convergence.csv` holds the ensemble convergence of the RWM mean. Diffusion domains include the physical spread; if you change duration or viscosity, enlarge them accordingly.
