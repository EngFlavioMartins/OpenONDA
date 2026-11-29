# Pitching NACA 0012 airfoil at $Re=1000$

A no-slip NACA 0012 airfoil pitches about its quarter chord in a uniform stream, $\alpha(t)=\alpha_0\sin(2\pi f t)$. The FVM box and mesh turn with the airfoil; one particle layer carries the outer wake. The [reference flow](reference_flow/README.md) solves the same moving-body problem with the FVM alone.

| Quantity | Value |
| --- | --- |
| Chord; freestream | 1 m; 1 m/s in $+x$ |
| Density; viscosity | 1 kg/m³; $10^{-3}$ m²/s |
| Pitch motion | $\alpha_0=10°$ about the quarter chord; $f=0.2$ Hz, $k=\pi f c/U_\infty=0.63$ |
| FVM domain | $[-1.6,2.6]\times[-1.2,1.2]$ m, in the frame of the airfoil, mid-chord at the origin |
| Cell and particle spacing | 0.025 m |
| FVM step; coupling interval | 0.005 s; 0.025 s |
| Statistics window | $20\le t<50$ s, the last six of ten pitch periods |

## Physics and numerical model

The mesh, transfer region and particle model follow the [elastically mounted cylinder](../04_oscillating_cylinder/README.md). Here the mesh turns instead of translating, so the coupled FVM box sweeps a different part of the particle domain at each angle. The transfer region, transfer lattice, interpolation stencils and walls are kept in the coordinates of the turning box; the particles stay in the inertial frame, which the pitch axis does not leave. Particle output and profiles are therefore at inertial positions, as in the reference.

Both runs use three outer PIMPLE passes per FVM step, which converge the steps of the accelerating mesh ([FVM moving meshes](../../../docs/fvm.md)).

## Run

Run commands from this directory.

```bash
(cd reference_flow && ./allrun.sh)
./allrun.sh
```

`./allrun.sh` starts from $t=0$; `./allcontinue.sh` resumes the latest accepted coupled backup. `python setup.py --end-time 0.5 --compute-device cpu` runs a short check on the CPU; the particle solver otherwise takes the GPU.

`--reynolds-number`, `--pitch-amplitude` (degrees) and `--frequency` (Hz) run another motion, in `solution/re_<Re>_pitch_<deg>_f_<Hz>`; the FVM-only run takes the same options. `--reynolds-number 500 --pitch-amplitude 13.5 --frequency 0.6366197723675814` and `--frequency 0.954929658551372` are the points $\omega c/U=4$ and 6 of Zaman et al. (2012), 18th Australasian Fluid Mechanics Conference, whose mean thrust coefficients serve as a check.

## Results

`./allplot.sh` writes PNG figures to `figures/` for the default motion and to `figures/<run>/` for the two points of Zaman et al., and the comparison with published values to `figures/validation`. The statistics come from the analysis of each run in `analysis/S1/` or `analysis/<run>/`, written by [`part2_analysis/analyse.py`](../part2_analysis/analyse.py); the figures that need them wait for it. `python -m assets.plot_results --run <run>` plots another motion, and `--case-dir` and `--comparison-dir` read runs kept elsewhere.

| File | Content |
| --- | --- |
| `figures/forces` | Pitch angle and drag, lift and quarter-chord moment coefficients against time, coupled against FVM-only, the statistics window shaded |
| `figures/phase_average` | The same over the pitch cycle in 64 bins, with the cycle-to-cycle standard deviation as a band |
| `figures/harmonics` | Amplitude and phase of harmonics 1 to 5 of the pitch frequency in drag, lift and moment, relative to $\sin(2\pi ft)$, with the standard errors of the amplitudes |
| `figures/spectra` | Power spectral densities of drag, lift and moment over the window, against $f/f_\mathrm{pitch}$ |
| `figures/wake_profiles` | Mean and rms of $u$ and $\omega_z$ on the lines $x=2c$ and $4c$ |
| `figures/circulation_budget` | Net circulation of the particle set (with the strength the outflow fringe removed), and with the FVM regions added, against its expected value, $-2\Omega A$ of the turning section times the span; and its residual over the total absolute strength of the particles |
| `figures/coupling_diagnostics` | Per coupling interval: residuals of the last coupling iteration against the tolerance, coupling iterations, near-wall circulation ratio of the vorticity transfer within its bounds, rms velocity mismatch at the FVM boundary per side of the turning box with the maximum |
| `figures/validation` | Mean thrust coefficient $C_T=-\overline{C_D}$ at $\mathrm{Re}=500$, 13.5° and $\omega c/U_\infty=4$ and 6 against Table 2 of Zaman et al. (2012), and the mean drag of the default motion beside that of the airfoil at rest at $\mathrm{Re}=1000$ (Kurtulus 2015) |
| `assets/published_values.csv` | The published values with their conditions, source, table or section, and how they were read |
| `assets/pitching_airfoil.gif` | The last two pitch periods: FVM vorticity in the turning box and particle vorticity outside it, with the lift and drag |
| `solution/fvm.pvd`, `solution/vpm.pvd` | Turning FVM fields and particle states |

`python -m assets.render_pitching_airfoil_animation presentation` writes `docs/assets/presentation/pitching_airfoil.mp4`, a 1920 × 1080 video of every saved state, as the [presentation videos](../../../docs/visualization.md#presentation-videos) of the other cases.

A run writes `samples/forces_history.csv`, the drag, lift and quarter-chord moment coefficients every 0.025 s, and `samples/vpm_transverse_x2.csv` and `samples/vpm_transverse_x4.csv`, the particle velocity and vorticity on the transverse lines $x=2$ and 4 m every 0.2 s.
