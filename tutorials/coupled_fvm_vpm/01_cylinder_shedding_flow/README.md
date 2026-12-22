# Cylinder shedding at $Re=150$

## Problem

A no-slip cylinder sheds a planar vortex street. The FVM resolves the wall and the vortex-formation region; one layer of vortex particles carries the outer wake. The [reference flow](reference_flow/README.md) solves the same problem with the FVM alone. The case is also the calibration study of the coupling interface: where the outer FVM boundary may lie, measured in lengths of the wake itself, and what the particles must resolve where eddies leave the mesh.

## Parameters

| Quantity | Value | Option |
| --- | --- | --- |
| Diameter $D$; freestream $U_\infty$ | 1 m; 1 m/s in $+x$ | |
| Density $\rho$ | 1 kg/m³ | |
| Reynolds number $U_\infty D/\nu$ | 150 | `--reynolds-number` |
| Cell and particle spacing $h$ | $0.04D$ | `--cell-size` |
| End time; averaging window | 60 s; 30 to 60 s | `--end-time` |

## Geometry and mesh

The [body-fitted mesh](../../../docs/user_guide/fvm_cases.md#mesh-setup) is cut from `geometry/cylinder_long.stl` and is one cell thick. The FVM box reaches $2.4D$ upstream (`--box-margin`) and to the sides (`--box-side`), and $4.4D$ downstream (`--box-downstream`). The mesher needs 8 cells between the cylinder and the outer FVM boundary, so $x_+\ge0.82D$ at $h=0.04D$. The particle domain is $[-5,30]\times[-5,5]$ m (`--wake-end` moves its downstream end), one particle layer thick. The mesh is built on the first run and stored in `mesh/`.

## Boundary and initial conditions

The cylinder is a no-slip wall. The outer FVM faces are the `numericalBoundary`: the particles provide the normal velocity and the normal gradient of tangential velocity through the [mixed boundary condition](../../../docs/theory/coupling.md#boundary-conditions). Free-slip planes bound the particle layer and make the particle velocity planar. Vorticity fades through an outflow fringe over the last 15 m of the particle domain, $15\le x\le30$ m.

Within the transfer region, FVM vorticity replaces particle vorticity at each coupling time. The transfer surface lies 8.75 cells inside the outer FVM boundary (`--transfer-inset`, [rule 8](../../../docs/user_guide/coupling.md#rule-8-keep-the-transfer-surface-inside-the-fvm-boundary)); below it a two-cell layer keeps the particle vorticity and a four-cell ramp raises the blending weight to one, where the replacement region starts. `--band-blending` adds a blending weight in the band from 3 cells inside the outer boundary to the replacement region.

A compact vortex behind the cylinder starts asymmetric shedding. The flow starts impulsively; `--inflow-ramp` instead raises the freestream from $0.3U_\infty$ to $U_\infty$ over the given time, for boxes whose side faces lie so close that an impulsive start crosses them too strongly.

## Models and numerics

The FVM uses PIMPLE with the WALE LES model, a step of 0.008 s that scales with $h$ (`--fvm-time-step`), and $N=5$ steps per coupling interval of 0.04 s (`--fvm-substeps`). The particles use Gaussian cores, RK2 transport, vector stretching and grid-based diffusion with the spectral eddy viscosity of the Kraichnan cusp ([LES](../../../docs/theory/vpm.md)), which follows the energy at the lattice cut-off and so leaves the laminar street nearly untouched. At these Reynolds numbers both models change little; the case tests that they do. `--closure dns` switches both models off, for the runs without a closure; the default is `--closure wale`. Compare such a run with a reference that was run with the same option, and give it its own `--name`. The coupler iterates each interval at most 6 times (`--coupling-iterations`), to a tolerance of $10^{-5}$ (`--coupling-tolerance`), from a linear first estimate. The run stops when the rms velocity mismatch on one side of the FVM box exceeds 0.1 $U_\infty$ (`--mismatch-limit`).

## Run

From this directory:

```bash
(cd reference_flow && ./allrun.sh)   # the FVM-only references
./allrun.sh                          # the coupled runs of the study
python -m postprocessing.validate    # loads and errors of the finished runs
python setup.py                      # the baseline alone
```

`./allrun.sh` resumes each coupled run from its latest coupled backup. `--name <run>` writes a run to `solution/study_2026-12/<run>`. `--compute-device cpu` keeps the particles off the GPU. On one CPU core and a GPU the baseline takes about five minutes of wall time per $D/U_\infty$, so 60 s take about five hours and the whole list about a week.

## Results

`postprocessing/validate.py` compares the mean drag, the lift amplitude (half the difference between the largest and the smallest lift coefficient) and the Strouhal number with the FVM-only run at the same Reynolds number, cells, FVM step and closure ([reference flow](reference_flow/README.md)), so that the FVM's own discretization error cancels. The averages cover the whole shedding periods in the window. The FVM-only domain has slip walls $H=32D$ apart and the coupled domain has none, so the reference is corrected for blockage (Allen and Vincenti 1944, in the form of Sadeh and Saharon 1982):

$$\frac{U'}{U_\infty}=1+\frac{\overline{C_D}}{4}\frac{D}{H}+0.82\left(\frac{D}{H}\right)^2,\qquad \frac{\overline{C_D}^{\,corr}}{\overline{C_D}}=1-\frac{\overline{C_D}}{2}\frac{D}{H}-2.47\left(\frac{D}{H}\right)^2.$$

The lift amplitude is divided by $(U'/U_\infty)^2$ and the Strouhal number by $U'/U_\infty$. The coupled runs are not corrected.

Every run changes one setting of the baseline, at the same or at another Reynolds number. Series L starts with the inflow ramped over 2 s and is averaged from 60 to 120 s, all other runs from 30 to 60 s.

| Series | Runs | What it measures |
| --- | --- | --- |
| base | `base`, `base_300` | the baseline at $Re=150$ and 300 |
| dns | `dns_100`, `dns`, `dns_300` | the effect of the closures: none in either solver, nor in the reference |
| B, first estimate | `Blag`, `Bext` | one FVM solve per interval, from the particle prediction alone or with the extrapolated change by the vorticity transfer |
| X, downstream face | $x_+/L_r=1.5$, 2.5 at $Re=100$ and 300; 1.2, 1.8 at $Re=150$ | whether $x_+/L_r$ places the face for any wake; the baseline has 2.8 |
| L, side faces | $1.2D$, $1.6D$, $2.4D$ | how close the side faces may come to the wake; the run at $2.4D$ isolates the ramp |
| R, cell size | $h=0.08$, 0.06, 0.03 $D$ | how fine the particles must be where the vortices leave the mesh; the time steps and interface widths scale with $h$ |
| T, transfer inset | band blending 0.3 from 3 cells | transfer close to the outer FVM boundary against the inset of 8.75 cells |
| N, coupling interval | $N=1$, 6 | the two ends of the coupling interval |
| F, end of the wake | fringe from $30D$ and $45D$ | the effect of the finite particle wake; from $45D$ also at $Re=300$ and with the face of `X1.2` |

`Bext` has a tolerance of 1000, which every interval meets in its first solve: the solver extrapolates the change by the transfer from converged intervals only.

$L_r$ is the mean recirculation length: the distance from the cylinder centre to the last point on the wake centreline where the time-mean streamwise velocity changes from negative to positive, measured in the reference at the same Reynolds number over $30\le tU_\infty/D\le60$. The position of the largest rms streamwise velocity, the other usual definition, moves by up to $0.2D$ between references because the maximum is flat. The references give $L_r=1.96D$ at $Re=100$, $1.58D$ at 150 and $1.17D$ at 300.

`postprocessing/paraview_state.py` opens the fields; `python -m postprocessing.render_cylinder_animation` redraws `media/cylinder_shedding.gif`.

## Limits

- The flow is planar: one cell and one particle layer across the span. It resolves no spanwise instability.
- Keep the downstream face behind the recirculation region. The study covers $x_+\ge1.5L_r$ at $Re=100$ and 300 and $x_+\ge1.2L_r$ at $Re=150$, and its rule does not extend to closer faces: the replacement region ends 14.75 cells ($0.59D$) inside $x_+$.
- The side faces were varied at $Re=150$ only.
- The end of the particle wake acts on the cylinder like a weak sink. A longer wake (`--wake-end`) lowers the errors and adds particles but no FVM cells.
- With side faces at $1.2D$ the startup vortex exceeds the default mismatch limit in the first coupling passes; such runs need `--inflow-ramp` and `--mismatch-limit 0.3`.

## References

The case is compared with its own FVM-only references; it uses no published data. The blockage correction is that of Allen, H. J. and Vincenti, W. G. (1944), NACA Report 782, as given for a circular cylinder by Sadeh, W. Z. and Saharon, D. B. (1982), NASA CR-3622.
