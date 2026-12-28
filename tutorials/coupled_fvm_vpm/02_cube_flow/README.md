# Coupled cube flow at $Re=1000$

## Problem

A uniform stream passes a no-slip unit cube. The FVM resolves separation from the cube and its near wake; vortex particles carry the outer wake. The drag, side force and lift are compared with the [reference flow](reference_flow/README.md), a body-fitted FVM grid study of the same problem.

<p align="center">
  <img src="media/cube_flow.gif" alt="Coupled FVM and VPM vorticity fields around a cube, with drag coefficient history" width="800">
</p>

## Parameters

| Quantity | Value |
| --- | --- |
| Cube side $D$; freestream $U_\infty$ | 1 m; 1 m/s in $+x$ |
| Density; kinematic viscosity | 1 kg/m³; 0.001 m²/s |
| Reynolds number $U_\infty D/\nu$ | 1000 |
| Cell and particle spacing $h$ | 0.045 m; cells of $h/8=0.0056$ m on the cube |
| End time; averaging window | 140 s; $60\le t\le140$ s |

## Geometry and mesh

`geometry/cube.stl` defines the cube, centred at the origin. The [body-fitted Cartesian mesh](../../../docs/user_guide/fvm_cases.md#mesh-setup) fills the FVM box $[-1.82,5.11]\times[-1.8,1.8]^2$ m with cells of size $h$, refined to $h/8$ on all faces of the cube (1,421,104 cells); it is built on the first run and stored in `mesh/`. The box ends 1.8 mean recirculation lengths ($2.9D$ in the reference) behind the centre of the cube, so that the wake vortices are formed inside the FVM. The particle domain is $[-4.5,18]\times[-3,3]^2$ m with particles on a lattice of spacing $h$.

## Boundary and initial conditions

The cube is a no-slip wall. On the outer FVM faces (`numericalBoundary`) the particles supply the normal velocity and the normal gradient of tangential velocity through the [mixed boundary condition](../../../docs/theory/coupling.md#boundary-conditions); the pressure has a fixed flux. The FVM replaces the particle vorticity inside the transfer region, with a two-cell buffer, a four-cell blending layer and a band blending weight of 0.3. Vorticity fades through an outflow fringe at $12\le x\le18$ m.

The flow starts from the freestream plus a small compact vortex half a side behind the cube, tilted in the $y$-$z$ plane, which starts asymmetric shedding in both the coupled and the reference case.

## Models and numerics

The FVM uses PIMPLE with the WALE LES model and a fixed step of 0.0025 s, which keeps the Courant number near 0.9 in the wall cells. The particles use Gaussian cores, RK2 transport, FMM induction and grid-based diffusion with the spectral eddy viscosity of the Kraichnan cusp ([LES](../../../docs/theory/vpm.md)). The coupling interval is 0.04 s (16 FVM steps), shorter only where the particle CFL number would pass 0.9. The coupler iterates each interval until the residual of the boundary data falls below $5\times10^{-5}$, at most 6 times; one or two iterations are usual. The published run used $10^{-5}$ up to $t=82$ s and this value from there on.

## Run

From this directory:

```bash
(cd reference_flow && python setup.py --name grid_h0045_dt0.0025 -h 0.045 --time-step 0.0025 --end-time 140)
./allrun.sh --cores 8
python -m postprocessing.validate
paraview --state=postprocessing/paraview_state.py
```

`./allrun.sh` starts from $t=0$; `./allcontinue.sh` resumes the latest coupled backup. `--end-time` shortens the run and `--compute-device cpu` keeps the particles off the GPU. The full run takes about a week with 10 FVM ranks and one GPU.

## Results

`python -m postprocessing.validate` compares the run with the reference `reference_flow/samples/grid_h0045_dt0.0025`, which has the wall cells, the cells around the cube and the FVM step of the coupled case. The averages run from 60 s to the end of the shorter run. The mean drag settles within tens of seconds; the rms side force and lift need the whole window. It writes `analysis/comparison_summary.csv`: mean drag, rms side force and lift of both runs and their differences, the rms velocity mismatch on each FVM face, the FVM budget error, the near-wall circulation ratio and the wall time per flow time.

The slip walls of the reference domain speed up the stream at the cube. The comparison divides the reference forces by $(U'/U)^2$ and its Strouhal number by $U'/U$, with Maskell's wake-blockage factor $(U'/U)^2 = 1 + 2.5\,C_D S/C$ ($S$ the frontal area, $C$ the cross-section between the walls): $U'/U = 1.008$, forces $-1.6$ %. The mean streamwise velocity beside the cube ($y=\pm2$ m) is 0.7 to 0.9 % higher in the reference, which confirms the size of the correction.

`postprocessing/paraview_state.py` shows the mid-plane FVM vorticity and the particles beside the drag history; `python -m postprocessing.render_cube_flow_animation` redraws `media/cube_flow.gif`.

## Limits

- The FVM box must contain the vortex formation region ([rule 3](../../../docs/user_guide/coupling.md#rule-3-hold-the-formation-region-in-the-replacement-region)). With the box ending at $x=3.6$ m, a stretched wake vortex forms just behind the downstream face and the boundary velocity mismatch grows to half the freestream.
- One coupling iteration per interval changes the drag by about 3 %, the size of the differences this case measures; keep the iterations on.
- The reference is bounded by slip walls and the coupled flow is not; the blockage correction above is an estimate.

## References

- Maskell (1963), the wake-blockage correction for bluff bodies in a closed tunnel. The case is otherwise compared with its own FVM-only reference.
