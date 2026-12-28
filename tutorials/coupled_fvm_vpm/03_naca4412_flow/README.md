# Coupled NACA 4412 wing at $10^\circ$ and $Re=1000$

## Problem

A finite NACA 4412 wing is pitched nose-up in a uniform stream. The FVM resolves the no-slip wing, its tips and near wake; vortex particles carry the trailing vortices and the outer wake. The lift and drag are compared with the [reference flow](reference_flow/README.md), an FVM-only solution of the same problem.

<p align="center">
  <img src="media/wing_flow.gif" alt="Coupled FVM and VPM vorticity around a finite NACA 4412 wing seen from above, with lift and drag histories" width="800">
</p>

## Parameters

| Quantity | Value |
| --- | --- |
| Chord $c$; span | 1 m; 5 m |
| Angle of attack; freestream | $10^\circ$; 1 m/s in $+x$ |
| Density; kinematic viscosity | 1 kg/m³; 0.001 m²/s |
| Reynolds number $U_\infty c/\nu$ | 1000 |
| Cell and particle spacing $h$ | 0.03 m ($c/33$); `--cell-size 0.04` gives the $c/25$ grid for the grid comparison. Each $h$ runs in its own copy of the case |
| End time; averaging window | 48 s; $36\le t\le48$ s, eight load periods |

## Geometry and mesh

`geometry/naca_surface.py` writes the analytical NACA 4412 surface. The section is cut at 92.7 % of the chord and closed by a half-circle trailing edge of 10 mm radius, so the wing ends at 0.937 c; flat caps close the tips.

The [body-fitted Cartesian mesh](../../../docs/user_guide/fvm_cases.md#mesh-setup) fills the FVM box $[-1.62,2.58]\times[-1.32,1.26]\times[-3.6,3.6]$ m on the lattice of the reference mesh (3,629,124 cells), with cells of $h$ away from the wing, $h/2$ = 0.015 m on its surface and $h/4$ = 0.0075 m on the first 20 % and the last 10 % of the chord. The mesher leaves fluid-cell centres inside a body part thinner than its wall cells ([known limitation](../../../docs/user_guide/fvm_cases.md#mesh-setup)), and these refinements keep the 20 mm trailing edge resolved. The six box faces form one coupling patch with exact Cartesian cells at faces, edges and corners. The mesh is built on the first run and stored in `mesh/`.

## Boundary and initial conditions

The wing is a no-slip wall. On the outer FVM faces the particles supply the normal velocity and the normal gradient of tangential velocity ([mixed boundary condition](../../../docs/theory/coupling.md#boundary-conditions)); the FVM replaces the particle vorticity inside the transfer region. A 12 m outflow fringe fades the trailing vorticity. The flow starts impulsively from the freestream; the starting vortex leaves the near wake before the statistics window.

## Models and numerics

The FVM uses PIMPLE with the WALE LES model, a Courant target of 0.9 (set by the cells of $h/4$) and a first step of 0.0026 s at $h=0.03$ m. The particles use Gaussian cores, RK2 transport, FMM induction and grid-based diffusion with the spectral eddy viscosity of the Kraichnan cusp ([LES](../../../docs/theory/vpm.md)).

The coupling interval is 0.08 s or 0.04 s (0.067 s on average), shorter only where the particle CFL number would pass 0.9. The 0.04 s intervals come from the profile and slice times, which match those of the reference. Every interval equals the sum of its FVM steps, so output times are fixed in physical time.

The coupler iterates each interval until the residual of the boundary data falls below $5\times10^{-5}$, at most 6 times. The published run used $10^{-5}$ up to $t\approx22$ s, before its averaging window, and this value from there on.

The trailing edge is thinner than the particle lattice, so a particle next to it can lack a bounded, moment-conserving stencil for the wall step of the grid diffusion. Such a particle keeps its strength without its first moments (`wall_fallback_limit`); the run stops if these particles carry more than 1 % of the total strength in one step.

## Run

From this directory:

```bash
(cd reference_flow && ./allrun.sh)
./allrun.sh --cores 8
python -m postprocessing.validate
paraview --state=postprocessing/paraview_state.py
```

`./allrun.sh` starts from $t=0$; `./allcontinue.sh` resumes the latest coupled backup. `--end-time` shortens the run and `--compute-device cpu` keeps the particles off the GPU. The FVM uses 8 MPI ranks and the particles one GPU; with 32 ranks (`--cores 32`) the full run takes about two and a half days.

## Results

`python -m postprocessing.validate` compares the run with the FVM-only reference in `reference_flow/` and writes `analysis/comparison_summary.csv`: mean drag and lift of both runs and their differences, the rms velocity mismatch on each FVM face, the FVM budget error, the near-wall circulation ratio and the wall time per flow time.

The forces are compared without a blockage correction. The reference domain is open in $y$ and its slip faces in $z$ lie 10.3 m beyond the tips; beside the tips ($z=\pm4$ m, $x=2$ m) the mean streamwise velocities of the two flows differ by under 0.01 %.

`postprocessing/paraview_state.py` shows the mid-span FVM vorticity, the tip vortices of the particles and the wing beside the force histories; `python -m postprocessing.render_wing_flow_animation` redraws `media/wing_flow.gif`.

## Limits

- The loads oscillate with a period of about 1.5 s and become periodic only after $t\approx36$ s; shorter runs give biased means.
- The blunt trailing edge replaces the sharp edge of the NACA 4412 section; the mesh cannot resolve a body part thinner than its wall cells.
- At the trailing edge the particle diffusion conserves strength but not its first moments.

## References

The case is compared with its own FVM-only reference; it uses no published data.
