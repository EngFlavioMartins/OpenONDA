# Two cylinders in tandem at $Re=500$

## Problem

Two circular cylinders of diameter $D$ have their centres $5D$ apart along a uniform stream at $Re=500$, where both wakes are three-dimensional. The spacing and Reynolds number are those of the three-dimensional simulations of Papaioannou, Yue, Triantafyllou and Karniadakis (2006), whose table 2 gives the drag of each cylinder and the Strouhal number. Each cylinder has its own FVM domain. The two domains do not touch, so the wake of the upstream cylinder crosses the gap as particles only and reaches the downstream domain through the same particle set. Both solvers are large-eddy simulations.

## Parameters

| Quantity | Value | Option |
| --- | --- | --- |
| Diameter $D$; centre spacing | 1 m; 5 m along $x$, upstream centre at the origin | |
| Freestream; Reynolds number $U_\infty D/\nu$ | 1 m/s in $+x$; 500 | |
| Span between free-slip planes | 2.08 m; 9.42 m for the span of Papaioannou et al. | `--span` |
| Heave of the downstream cylinder | none; $y=0.2D\sin(2\pi f t)$ with a frequency $f$ | `--heave-frequency` |
| End time; statistics | 110.4 s, about 21 shedding periods; the whole periods after 48 s | `--end-time` |

## Geometry and mesh

Each mesh is a two-dimensional octree section through `geometry/cylinder_long.stl`, extruded across the span; the setup writes the positioned cylinders to `geometry/cylinder_<name>.stl`. On the 2.08 m span the cells are 0.08 m at the interface and across the span, refined in two levels to 0.02 m at the wall, in 26 layers (106,964 and 109,720 cells). On the 9.42 m span they are 0.06 m and 0.015 m, in 157 layers. Each mesh is built on the first run and stored in `mesh/`.

Both FVM boxes span $[-1.6,2.56]\times[-2.4,2.4]$ D about their centres. The mesher moves each face out to a lattice shared by both domains, on which 5 D is not a whole number of nodes, so on the 9.42 m span they come out as $[-1.62,2.58]$ and $[-1.64,2.56]$ D and leave a gap of 0.78 D. Each box holds the recirculation region behind its cylinder (1.68 D behind the upstream one); its replacement region, 14.75 spacings inside the box, ends at about one recirculation length. The wake fluctuation on the side faces stays below $0.2U_\infty$. The particle domain is $[-4,25]\times[-5,5]$ m.

## Boundary and initial conditions

The cylinders are no-slip walls. The span faces are free-slip planes in the FVM and slip planes of the particle induction. On the outer face of each FVM domain the particles supply the normal velocity and the normal gradient of tangential velocity ([mixed boundary condition](../../../docs/theory/coupling.md#boundary-conditions)). An outflow fringe fades the vorticity over the last 10 m of the particle domain. A start-up vortex behind each cylinder breaks the wake symmetry; its strength varies along the span with the slip-plane modes nearest mode A and mode B (3.77 D and 0.99 D on the 9.42 m span), which starts the three-dimensional instability.

## Models and numerics

The coupled solver holds one FVM domain per cylinder and one particle set ([several FVM domains](../../../docs/user_guide/coupling.md#several-fvm-domains)). In each coupling interval the particles advance once; the boundary data of both domains are evaluated from the whole particle field; both domains advance with their own steps; the vorticity of each domain replaces the particles of its transfer region; and the boundary data are evaluated again after both transfers. The iterations converge when both domains meet the tolerances. Before the first step the solver checks that the remeshing regions of the two domains stay apart over the run, so the two transfers change distinct particles.

The FVM uses PIMPLE with two outer correctors, the equilibrium Smagorinsky model and a step of 0.008 s; the coupling interval is 0.048 s, six FVM steps. The particles use the spectral eddy viscosity of the Kraichnan cusp ([LES](../../../docs/theory/vpm.md)), and the diffusion lattice is projected onto its divergence-free part before each regeneration (`gbd(solenoidal_projection=True)`, [GBD](../../../docs/theory/vpm.md)), which keeps the divergence error bounded over the wake transition. With `--heave-frequency` the downstream cylinder moves on its own mesh; the particles stay in the inertial frame and the coupling geometry of the moving domain is kept in its body coordinates.

## Run

From this directory:

```bash
./allrun.sh                       # fixed cylinders, 2.08 m span
python setup.py --span 9.42       # the span of Papaioannou et al., 48 FVM ranks per domain
python -m postprocessing.validate
```

`./allrun.sh` runs the fixed cylinders into `solution/fixed/` and `samples/fixed/`; `--heave-frequency f` runs into `solution/heaving/` and `--span 9.42` into `solution/span_9.42D/`. `./allcontinue.sh` resumes the latest coupled backup. `python setup.py --end-time 0.096 --compute-device cpu` runs a short check on the CPU. The 9.42 m span needs a GPU of 32 GB or more and about ten times the memory, time and disk of the short span. `--cores` sets the FVM ranks per domain; the domains are solved one after the other.

## Results

`python -m postprocessing.validate` computes the mean drag of each cylinder and the Strouhal number of each lift over the whole cycles of the downstream lift after the start-up, and compares them with `reference_data/published_values.csv`: the mean drag of each cylinder and the Strouhal number at $Re=500$ and $P/D=5$ with 32 and 64 Fourier planes, and the single cylinder at $Re=500$, read directly from table 2 (appendix A.2) of Papaioannou et al. It can follow a run while it writes.

A run writes per cylinder `samples/<run>/<cylinder>/forces_history.csv` every coupling interval and `fvm_slice_z0_*.vts` every 0.48 s; the heaving cylinder also writes `motion_history.csv`. The particle samples are `flow_integrals.csv` every coupling interval and `<cylinder>_transverse_x2D.csv` and `_x4D.csv`, velocity and vorticity on mid-span lines 2 and 4 D behind each cylinder, every 0.144 s; the 9.42 m span adds lines along the span. Fields are written every 0.192 s (0.096 s on the 9.42 m span) with a backup every tenth frame. `paraview --state=postprocessing/paraview_state.py` shows both FVM boxes and the shared particle wake beside the force histories.

## Limits

- Papaioannou et al. use a periodic span of $3\pi D$; this case has free-slip planes 9.42 D apart (or 2.08 D), so the spanwise correlation is not comparable; compare the mean drag and the Strouhal number.
- [Rule 3](../../../docs/user_guide/coupling.md#rule-3-hold-the-formation-region-in-the-replacement-region) asks for a replacement region ending 1.14 recirculation lengths behind the cylinder; here it ends at one recirculation length, which keeps the boxes apart. Ending it at one recirculation length changes the lift amplitude by about 0.6 percentage points.
- The 0.08 m particle spacing of the short span makes this a coarse LES of a flow that the reference resolves by DNS.

## References

- Papaioannou, Yue, Triantafyllou and Karniadakis (2006). J. Fluid Mech. 558, 387-413. [doi:10.1017/S0022112006000139](https://doi.org/10.1017/S0022112006000139).
