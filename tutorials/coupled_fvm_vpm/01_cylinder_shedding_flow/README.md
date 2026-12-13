# Cylinder shedding at $Re=150$

A no-slip cylinder sheds a planar vortex street. The FVM resolves the wall and the vortex-formation region; one layer of vortex particles carries the outer wake. The [reference flow](reference_flow/README.md) solves the same problem with the FVM alone. The case is also the calibration study of the coupling interface: where the outer FVM boundary may lie, measured in lengths of the wake itself, and what the particles must resolve where eddies leave the mesh.

| Quantity | Value |
| --- | --- |
| Diameter $D$; freestream $U_\infty$ | 1 m; 1 m/s in $+x$ |
| Density $\rho$; viscosity $\nu$ | 1 kg/m³; $1/150$ m²/s |
| FVM domain | $[-2.4,4.4]\times[-2.4,2.4]$ m |
| VPM domain; outflow fringe | $[-5,30]\times[-5,5]$ m; $x\in[15,30]$ m |
| Cell and particle spacing | 0.04 m |
| FVM step; coupling interval | 0.008 s; 0.04 s ($N=5$ substeps) |

## Default setup

The defaults of `setup.py` are the baseline of the study.

| Setting | Value | Option |
| --- | --- | --- |
| Reynolds number | 150 | `--reynolds-number` |
| Cell and particle spacing | $h=0.04D$ | `--cell-size` |
| FVM step; coupling interval | 0.008 s, scaled with $h$; 0.04 s ($N=5$) | `--fvm-substeps` |
| Coupling iterations | at most 6, to the tolerance $10^{-5}$ from a linear first estimate | `--coupling-iterations`, `--coupling-tolerance` |
| Upstream face | $2.4D$ | `--box-margin` |
| Side faces | $2.4D$ | `--box-side` |
| Downstream face $x_+$ | $4.4D$ | `--box-downstream` |
| Transfer inset | 8.75 cells | `--transfer-inset` |
| Band blending | off | `--band-blending` |
| Inflow | impulsive start | `--inflow-ramp` |
| End time; fields from | 60 s; 30 s | `--end-time` |

## Physics and numerical model

The [body-fitted mesh](../../../docs/fvm.md#mesh-setup) is cut from `geometry/cylinder_long.stl`. Its outer faces are the `numericalBoundary`: particles provide normal velocity and the normal gradient of tangential velocity through the [mixed boundary condition](../../../docs/coupling.md#boundary-conditions).

Within the transfer region, FVM vorticity replaces particle vorticity at each coupling time. Below the transfer surface, a zero-weight layer of two cells keeps the particle vorticity, and a blending ramp of four cells raises the blending weight to one at $\delta_1=6$ cells, where the replacement region starts. The particles use Gaussian cores, RK2 transport, vector stretching and grid-based diffusion. Free-slip planes bound the single particle layer and reproduce the planar velocity field.

The particles diffuse on the grid-based-diffusion lattice with the spectral eddy viscosity of the Kraichnan cusp ([LES](../../../docs/vpm.md)), which follows the energy at the lattice cut-off and so leaves the laminar vortex street nearly untouched. The FVM uses the equilibrium Smagorinsky model, in the coupled case and in the reference. At these Reynolds numbers both models should change little; running them here tests that.

A compact vortex behind the cylinder starts asymmetric shedding. An impulsively started flow crosses side faces close to the cylinder too strongly: with the sides at $1.2D$ the boundary mismatch stopped the run at its first step. `--inflow-ramp` raises the freestream from 0.3 $U_\infty$ to $U_\infty$ over the given time instead. The startup vortex still exceeds the default mismatch limit of 0.1 $U_\infty$ in the first coupling passes of a run whose faces lie this close, so those runs use `--mismatch-limit 0.3`.

## Run

Run commands from this directory.

```bash
(cd reference_flow && ./allrun.sh)   # the FVM-only references
./allrun.sh                          # the coupled runs of the study
```

`./allrun.sh` resumes each coupled run from its latest coupled backup. Each run writes to `solution/study_2026-12/<name>`.

## The study

Every run changes one setting of the baseline and ends at $tU_\infty/D=60$; statistics cover whole shedding periods from 30 on.

| Series | Runs | What it measures |
| --- | --- | --- |
| X, downstream face | $x_+/L_f$ from 0.5 to 2.5 at $Re=100$, from 0.64 to 2.5 at $Re=300$ | whether the error depends on $x_+/L_f$ alone, so that one rule places the face for any wake |
| L, side faces | $1.2D$, $1.6D$, $2.4D$, with the inflow ramped over 2 s | how close the side faces may come to the wake; the run at $2.4D$ isolates the ramp |
| R, particles across a vortex core | $h=0.08$, 0.06, 0.03 $D$ | how fine the particles must be where the vortices leave the mesh. The FVM step, coupling interval and interface widths scale with $h$ |
| T, transfer inset | band blending 0.3 from 3 cells | transfer close to the outer FVM boundary against the inset of 8.75 cells |
| N, coupling interval | $N=1$, 6 | the two ends of the coupling interval |

**Formation length.** $L_f$ is the distance from the cylinder centre to the end of the mean recirculation region: the last point on the wake centreline $y=0$ where the time-mean streamwise velocity changes from negative to positive. It is measured in the reference at the same Reynolds number, over whole shedding periods from $tU_\infty/D=30$. The position of the largest rms streamwise velocity, the other usual definition, moves by up to $0.2D$ between references because the maximum is flat, so it is not used. The references give $L_f=2.03D$ at $Re=100$, $1.68D$ at 150 and $1.31D$ at 300.

**Limit of the X series.** The mesher needs 8 cells between the cylinder and the outer FVM boundary, so $x_+\ge0.82D$ at $h=0.04D$, which is $0.63L_f$ at $Re=300$. The replacement region ends 14.75 cells ($0.59D$) inside $x_+$.

**Error.** The mean drag, the Strouhal number and the rms lift are compared with the FVM-only run at the same Reynolds number, cells and FVM step ([reference flow](reference_flow/README.md)), so the FVM's own discretization error cancels. The FVM-only domain has slip walls at $y=\pm16D$ (blockage $D/H=1/32$); the coupled domain has none.
