# Cylinder shedding at $Re=150$

A no-slip cylinder sheds a planar vortex street. The FVM resolves the wall and the vortex-formation region; one layer of vortex particles carries the outer wake. The [reference flow](reference_flow/README.md) solves the same problem with the FVM alone. The case is also the calibration study of the coupling interface: how much each interface setting changes the answer, and at what cost.

| Quantity | Value |
| --- | --- |
| Diameter $D$; freestream $U_\infty$ | 1 m; 1 m/s in $+x$ |
| Density $\rho$; viscosity $\nu$ | 1 kg/m³; $1/150$ m²/s |
| FVM domain | $[-2.4,4.4]\times[-2.4,2.4]$ m |
| VPM domain; outflow fringe | $[-5,30]\times[-5,5]$ m; $x\in[15,30]$ m |
| Cell and particle spacing | 0.04 m |
| FVM step; coupling interval | 0.008 s; 0.04 s ($N=5$ substeps) |

## Default setup

The defaults of `setup.py` are the settings of run D3 of the study. The baseline of the study is A (box margin 4.0 D), see below.

| Setting | Value |
| --- | --- |
| Cell and particle spacing | $h=0.04D$ |
| FVM step; coupling interval | 0.008 s; 0.04 s ($N=5$) |
| Coupling iterations | at most 6, to the tolerance $10^{-5}$ from a linear first estimate |
| Transfer inset | 8.75 cells |
| FVM box margin | $2.4D$ upstream and sideways, $4.4D$ downstream |
| Particle integration; vorticity floor | RK2; $10^{-2}$ s$^{-1}$ |

```bash
python setup.py --box-margin 2.4 --transfer-inset 8.75 --fvm-substeps 5 --end-time 100 --name D3_box2.4_sub5_inset8.75
```

## Physics and numerical model

The [body-fitted mesh](../../../docs/fvm.md#mesh-setup) is cut from `assets/cylinder_long.stl`. Its outer faces are the `numericalBoundary`: particles provide normal velocity and the normal gradient of tangential velocity through the [mixed boundary condition](../../../docs/coupling.md#boundary-conditions).

Within the transfer region, FVM vorticity replaces particle vorticity at each coupling time. Below the transfer surface, a zero-weight layer of two cells keeps the particle vorticity, and a blending ramp of four cells raises the blending weight to one at $\delta_1=6$ cells, where the replacement region starts. The particles use Gaussian cores, RK2 transport, vector stretching and grid-based diffusion. Free-slip planes bound the single particle layer and reproduce the planar velocity field.

The particles diffuse on the grid-based-diffusion lattice with the spectral eddy viscosity of the Kraichnan cusp ([LES](../../../docs/vpm.md)), which follows the energy at the lattice cut-off and so leaves the laminar vortex street nearly untouched.

A compact vortex behind the cylinder starts asymmetric shedding.

## Run

Run commands from this directory.

```bash
(cd reference_flow && ./allrun.sh)   # the FVM-only references
./allrun.sh                          # the 18 coupled runs of the study
./allplot.sh                         # statistics, errors and figures
```

`./allrun.sh` resumes each coupled run from its latest coupled backup. Each run writes to `solution/sensitivity_analysis/<name>`.

## The study

The baseline of the study is A, the largest FVM box. The box runs D1–D4 are compared with A. Every run of the groups H, B, N, I and P holds the settings of D3 and changes one of them. Labels, groups and roles are listed in one map, `~/openonda_runs/coupled_fvm_vpm/01_cylinder_shedding_flow/assets/cases.json`. Apart from D3, which runs to $tU_\infty/D=100$, every run ends at 55 (the stored runs were continued to 100).

| Group | Runs | What it measures |
| --- | --- | --- |
| D, FVM box margin | A (4.0 $D$, baseline of the study), D1 (1.6), D2 (2.0), D3 (2.4), D4 (3.2) | how far from the body the particles can supply the boundary data; D3 also gives the uncertainty of the statistics window |
| N, coupling interval | N1, N2, N3, N6: $N=1$, 2, 3, 6 | the error added at each transfer, from a transfer every FVM step to $N=6$, near the interval at which the particle-strain limit starts to shorten the interval |
| B, coupling iterations | B1 one pass (`_k1`); B2, B3 tolerance $10^{-3}$ (`_tol1e-3`) and $10^{-4}$ (`_tol1e-4`), linear first estimate; B4 tolerance $10^{-5}$, constant first estimate (`_const`) | the error of an unconverged coupling, against the converged-coupling limit |
| I, transfer inset | I4, I14: 4, 14 cells | how close to the outer FVM boundary the FVM vorticity can be handed to the particles |
| H, spatial resolution | H1 $h=0.08$ m at $N=3$, H2 $0.06$ m at $N=4$, against $h=0.04$ m at $N=6$ (N6) | the spatial convergence of the coupling error at the fixed coupling interval 0.048 s. The FVM step, particle spacing and interface widths scale with the cells |
| P, particle spacing | P2: 0.08 m (`_hp0.08`) | particles twice as coarse as the cells |

The folder names are `<label>_box<margin>_sub<N>_inset<cells>`, followed by one suffix for each setting that differs from D3.

### Error

Statistics, over whole shedding periods:
- the mean drag $\bar C_D$;
- the Strouhal number $St$, from upward lift crossings;
- the rms lift $C_{L,\mathrm{rms}}$.

The error of a run is the coupling error $e = Q_\mathrm{FVM\text{-}VPM}/Q_\mathrm{FVM}(h,\Delta t_\mathrm{FVM}) - 1$. It is measured against the FVM-only run with the same cells and FVM step ([reference flow](reference_flow/README.md)), so the FVM's own discretization error cancels. That error is measured separately, as the change between the reference grids.

**Blockage.** The FVM-only domain has slip walls at $y=\pm16D$ (blockage $D/H=1/32$); the coupled domain has none. FVM-only values are corrected with Allen and Vincenti's expressions (Sadeh and Saharon 1982), with the freestream speed-up $U'/U = 1 + \tfrac14 C_D\,D/H + 0.82\,(D/H)^2$:
- drag by the complete expression $C_D\,(1 - \tfrac12 C_D\,D/H - 2.467\,(D/H)^2)$ (their eq. 3.5), which includes the drag of the axial pressure gradient that scaling by $(U/U')^2$ leaves out;
- lift by $(U/U')^2$;
- $St$, velocities and vorticity by $U/U'$.

### Statistics window and its uncertainty

Runs are compared over $40\le tU_\infty/D\le55$, the window every run covers. The lift amplitude still grows in this window, so a difference between two runs is resolved only when it exceeds the uncertainty of the window (`assets/window_uncertainty.py`). The uncertainty has two terms:
- $\sigma_w$, the spread of a statistic between 15 s windows of the developed flow, slid in steps of 2.5 s from 55 s to the end of each run that reaches 95 s (the coupled run D3 and the FVM-only references);
- $s_d$, the spread between those runs of the drift of the 40–55 s value from the developed mean.

An error is a difference of two runs over the same window, so its standard uncertainty is $\sigma=\sqrt{2\sigma_w^2+s_d^2}$. The figures draw $\pm2\sigma$; an error inside that bar is reported as not resolved. The forces and profiles of D3 use every whole period from 55 s to the end of its run.

## Results

To be filled from the runs of the current transfer. `./allplot.sh` writes to `figures/`:

| File | Content |
| --- | --- |
| `forces`, `velocity_profiles`, `vorticity_profiles` | D3 against the FVM-only reference |
| `velocity_fields/phase<bin>`, `vorticity_fields/phase<bin>` | D3 against the FVM-only reference: fields averaged in 12 bins of the shedding phase from 55 s, and their difference (`auxiliary/field_differences.csv`) |
| `error_overview` | error of every run, with the window uncertainty |
| `error_coupling_interval` | group N: error against the coupling interval |
| `error_coupling_iterations` | group B: error and mean iteration count against the tolerance |
| `error_domain` | groups D and I: error against the box margin and the transfer inset |
| `error_cell_size` | groups H and P: error against the cell size and the particle spacing |
| `interface_measures` | boundary mismatch per side, circulation-budget error, near-wall circulation ratio |
| `cost_accuracy` | wall time per flow time against the error |
| `study_summary.csv` | every statistic, error and uncertainty, one row per run |

## Rules for a user

To be drawn from the results above.
