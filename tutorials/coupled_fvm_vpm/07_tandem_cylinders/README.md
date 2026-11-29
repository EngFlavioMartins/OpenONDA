# Two cylinders in tandem at $Re=150$

Two circular cylinders of diameter $D$ have their centres $8D$ apart along a uniform stream. Each cylinder carries the FVM domain, mesh, time steps and transfer settings of the baseline run of the [single cylinder](../01_cylinder_shedding_flow/README.md); the two FVM domains do not touch, so the wake of the upstream cylinder crosses the gap as particles only and reaches the outer boundary of the downstream domain through the same particle set. The [reference flow](reference_flow/README.md) solves both cylinders on one FVM mesh.

| Quantity | Value |
| --- | --- |
| Diameter; centre spacing | 1 m; 8 m along $x$, upstream centre at the origin |
| Freestream; Reynolds number | 1 m/s in $+x$; $UD/\nu=150$ |
| FVM domain of each cylinder | $[-2.4,4.4]\times[-2.4,2.4]$ m about its centre, the box of case 01 |
| Cell and particle spacing | 0.04 m |
| FVM step; coupling interval | 0.008 s; 0.04 s, five FVM steps |
| Particle domain | $[-5,38]\times[-5,5]$ m, outflow fringe over the last 15 m |
| End time | 200 s |

## Physics and numerical model

The coupled solver holds one FVM domain per cylinder and one particle set. In each coupling interval the particles advance once; the boundary data of both outer boundaries are evaluated from the whole particle field; both FVM domains advance with their own substeps; the vorticity of each domain replaces the particles of its transfer region; and the boundary data of both domains are evaluated again from the particles after both transfers. The coupling iterations converge when both domains meet the tolerances. Before the first step the solver checks that the remeshing regions of the two domains stay at least four particle spacings apart over the run, so that the two transfers change distinct particles.

With `--heave-frequency f` the downstream cylinder heaves across the stream, $y=0.2D\sin(2\pi f t)$, on its own moving mesh. The particles then stay in the inertial frame, and the coupling geometry of the moving domain is kept in its body coordinates.

## Run

Run commands from this directory.

```bash
(cd reference_flow && ./allrun.sh)
./allrun.sh
```

`./allrun.sh` runs the fixed cylinders from $t=0$ into `solution/fixed/` and `samples/fixed/`; `python setup.py --heave-frequency f` runs the heaving downstream cylinder into `solution/heaving/`. `--reynolds-number 100` runs the fixed cylinders at $\mathrm{Re}=100$ into `solution/fixed_re100/`, the spacing and Reynolds number of the published two-dimensional tandem simulations of Sharman et al. (2005) and Didier (2007); `(cd reference_flow && python setup.py --name fixed_re100 --reynolds-number 100)` is its FVM-only run. `./allcontinue.sh` resumes the latest accepted coupled backup. `python setup.py --end-time 0.12 --compute-device cpu` runs a short check on the CPU; the particle solver otherwise takes the GPU.

## Results

`./allplot.sh` writes PNG figures to `figures/<run>/` for the fixed cylinders, the heaving downstream cylinder and the fixed cylinders at $\mathrm{Re}=100$, and the comparison with published values to `figures/validation`. The statistics come from the analysis of each run in `analysis/S4a/`, `analysis/S4b/` or `analysis/<run>/`, written by [`part2_analysis/analyse.py`](../part2_analysis/analyse.py); the figures that need them wait for it. `python -m assets.plot_results --run <run>` plots one run, and `--case-dir` and `--comparison-dir` read runs kept elsewhere.

| File | Content |
| --- | --- |
| `figures/<run>/forces` | Drag and lift coefficients of both cylinders against time, coupled against FVM-only, the statistics window shaded |
| `figures/<run>/phase_average` | The same over the cycle of the downstream lift (fixed) or of the heave in 64 bins, with the cycle-to-cycle standard deviation as a band |
| `figures/<run>/spectra` | Power spectral densities of lift and drag over the window, against $fD/U_\infty$ |
| `figures/<run>/lift_phase` | Lift of both cylinders over the last three cycles, and the lag of the downstream lift behind the upstream lift, wrapped to $[-\pi,\pi)$, per cycle from the up-crossings and over the window from the cross-spectrum |
| `figures/<run>/heave` | Heave and lift of the downstream cylinder against time (heaving runs) |
| `figures/<run>/wake_profiles` | Mean and rms of $u$ and $\omega_z$ on the lines 2 D and 4 D behind each cylinder |
| `figures/<run>/circulation_budget` | Net circulation of the particle set (with the strength the outflow fringe removed), and with the FVM regions added, against its expected value, zero; and its residual over the total absolute strength of the particles |
| `figures/<run>/coupling_diagnostics` | Per coupling interval: residuals of the last coupling iteration against the tolerance, coupling iterations, near-wall circulation ratio of the vorticity transfer within its bounds, rms velocity mismatch at the FVM boundary, the largest of the box sides of each domain, with the maximum |
| `figures/validation` | At $\mathrm{Re}=100$, $L/D=8$, against Didier (2007) and Sharman et al. (2005) as Didier re-plots them; at $\mathrm{Re}=150$ against the tandem runs of Liu and An (2018) at $L/D=5$, 10 and 20 and the single cylinder of Qu et al. (2013): Strouhal number, lift lag, mean drag and rms lift of each cylinder |
| `assets/published_values.csv` | The published values with their uncertainty, conditions, source, table or figure, and how they were read |
| `assets/tandem_cylinders.gif` | The fixed cylinders over their last two shedding periods: FVM vorticity in both boxes and particle vorticity outside them, with the lift of both |

`python -m assets.render_tandem_cylinders_animation presentation` writes `docs/assets/presentation/tandem_cylinders.mp4`, a 1920 × 1080 video of every saved state of the fixed cylinders (`--run` names another run), as the [presentation videos](../../../docs/visualization.md#presentation-videos) of the other cases.

A run writes, per cylinder, `samples/<run>/<cylinder>/forces_history.csv` (pressure and viscous forces and moments every 0.04 s) and `fvm_transverse_x2D.csv`; the heaving cylinder also writes `motion_history.csv`. The particle samples are `samples/<run>/flow_integrals.csv` every coupling interval and `samples/<run>/<cylinder>_transverse_x2D.csv` and `_x4D.csv`, velocity and vorticity on transverse lines 2 and 4 D behind each cylinder every 0.12 s.
