# Two cylinders in tandem at $Re=500$

Two circular cylinders of diameter $D$ have their centres $5D$ apart along a uniform stream at $Re=500$, where both wakes are three-dimensional: the spacing and Reynolds number of the three-dimensional simulations of Papaioannou, Yue, Triantafyllou and Karniadakis (2006), *J. Fluid Mech.* 558, 387–413 ([doi:10.1017/S0022112006000139](https://doi.org/10.1017/S0022112006000139)), whose table 2 gives the drag of each cylinder and the Strouhal number. A span of 2.08 D lies between free-slip planes. Each cylinder has its own FVM domain; the two domains do not touch, so the wake of the upstream cylinder crosses the gap as particles only and reaches the outer boundary of the downstream domain through the same particle set. Both solvers are large-eddy simulations.

| Quantity | Value |
| --- | --- |
| Diameter; centre spacing | 1 m; 5 m along $x$, upstream centre at the origin |
| Freestream; Reynolds number | 1 m/s in $+x$; $UD/\nu=500$ |
| Span | 2.08 m between free-slip planes |
| FVM domain of each cylinder | $[-1.6,2.56]\times[-2.4,2.4]$ m about each centre, the same for both, extruded over the span; on the 9.42 D span they come out 4.2 D long and 0.78 m apart |
| Cell and particle spacing | 0.08 m at the interface and across the span, 0.02 m at the wall; 106,964 and 109,720 cells |
| FVM step; coupling interval | 0.008 s; 0.048 s, six FVM steps |
| Particle domain | $[-4,25]\times[-5,5]$ m, outflow fringe over the last 10 m |
| End time; statistics window | 110.4 s, about 21 shedding periods; the whole periods after 48 s |

## Physics and numerical model

The coupled solver holds one FVM domain per cylinder and one particle set. In each coupling interval the particles advance once; the boundary data of both outer boundaries are evaluated from the whole particle field; both FVM domains advance with their own substeps; the vorticity of each domain replaces the particles of its transfer region; and the boundary data of both domains are evaluated again from the particles after both transfers. The coupling iterations converge when both domains meet the tolerances. Before the first step the solver checks that the remeshing regions of the two domains stay apart over the run, so that the two transfers change distinct particles ([several FVM domains](../../../docs/coupling.md#several-fvm-domains)).

Each mesh is a two-dimensional octree section through its cylinder, cells of 0.08 m refined in two levels to 0.02 m at the wall, extruded across the span in 26 layers; the span faces are free-slip planes, as the slip planes of the particle induction. Papaioannou et al. use a periodic span of $3\pi D$. The start-up vortex behind each cylinder breaks the wake symmetry; its strength varies along the span, which starts the three-dimensional instability. The FVM uses the equilibrium Smagorinsky model and the particles the spectral eddy viscosity of the Kraichnan cusp ([LES](../../../docs/vpm.md)). Before each regeneration the diffusion lattice is projected onto its divergence-free part (`gbd(solenoidal_projection=True)`, [GBD](../../../docs/vpm.md)): without it the divergence error of the particles grew over the wake transition until stretching stopped the run.

Both boxes are 4.2 D long and 4.8 D wide; on the 9.42 D span they come out as $[-1.62,2.58]$ and $[-1.64,2.56]$ D about their centres (the mesher moves each face out to one 0.03 m lattice shared by both domains, on which the 5 D between the centres is not a whole number of nodes), and leave a gap of 0.78 D between them, which only the particles cross. Each box holds the recirculation region behind its cylinder (mean length 1.68 D behind the upstream one, measured on a 9.44 D span); its replacement region, 14.75 spacings (0.885 D) inside the box, ends at about 1.68 D, one recirculation length. The placement rule of the [coupling set-up](../../../docs/coupling.md#geometry-and-mesh) asks for 1.14 recirculation lengths, which would end the upstream box at 2.8 D and leave 0.6 D between the boxes; the placement study found that ending the replacement region at the recirculation length costs 0.6 percentage points of lift amplitude. The wake fluctuation on the side faces stays below $0.2U_\infty$. Each box starts 1.6 D ahead of its cylinder, the shortest inflow of the placement study.

With `--heave-frequency f` the downstream cylinder heaves across the stream, $y=0.2D\sin(2\pi f t)$, on its own moving mesh. The particles then stay in the inertial frame, and the coupling geometry of the moving domain is kept in its body coordinates.

## Reference data

| File | Content | Source | How it was read |
| --- | --- | --- | --- |
| `assets/published_values.csv` | Mean drag coefficient of each cylinder and the Strouhal number at $\mathrm{Re}=500$ and $P/D=5$, with 32 and 64 Fourier planes; the single cylinder at $\mathrm{Re}=500$ | Papaioannou, Yue, Triantafyllou and Karniadakis (2006), *J. Fluid Mech.* 558, 387–413, [doi:10.1017/S0022112006000139](https://doi.org/10.1017/S0022112006000139): table 2 (appendix A.2) | read directly |

Their simulation is a spectral/hp DNS with a periodic span of $3\pi D$; this case has a span of 2.08 D between free-slip planes. `python -m assets.validate` computes the mean drag of each cylinder and the Strouhal number of each lift over the whole cycles of the downstream lift after the start-up, so the comparison can be followed while the run writes.

## Run

Run commands from this directory.

```bash
./allrun.sh
```

`./allrun.sh` runs the fixed cylinders from $t=0$ into `solution/fixed/` and `samples/fixed/`; `python setup.py --heave-frequency f` runs the heaving downstream cylinder into `solution/heaving/`. `--span 9.42` runs either into `solution/span_9.42D/`: the span of Papaioannou et al., $3\pi D$ to 0.05 %, between free-slip planes in place of their periodic ends, on a finer grid than the short span (particles and interface cells of 0.06 m, a 0.015 m wall cell, an FVM step of 0.008 s), meshes of 157 layers and 48 FVM cores, one pool shared by the two cylinders, on a GPU of 32 GB or more; its start-up vortices seed the slip-plane modes nearest mode A and mode B (3.77 D and 0.99 D), and it writes `<cylinder>_spanwise_x2D.csv` and `_x4D.csv`, lines along the span 2 and 4 D behind each cylinder. Its fields are written every 0.096 s, 1,150 frames, for videos as smooth as the cube flow's. It needs about ten times the memory, time and disk of the short span. `./allcontinue.sh` resumes the latest accepted coupled backup. `python setup.py --end-time 0.096 --compute-device cpu` runs a short check on the CPU; the particle solver otherwise takes the GPU.

## Results

`paraview --state=assets/paraview_state.py` shows the two FVM boxes and the shared particle wake beside the drag and lift histories of both cylinders. The statistics come from the analysis of each run in `analysis/S4a/` and `analysis/S4b/`, written by [`part2_analysis/analyse.py`](../part2_analysis/analyse.py).

| File | Content |
| --- | --- |
| `assets/published_values.csv` | The published values with their conditions, source, table, and how they were read |

A run writes, per cylinder, `samples/<run>/<cylinder>/forces_history.csv` (pressure and viscous forces and moments of the span every coupling interval) and `fvm_slice_z0_*.vts` (the FVM mid-span section every 0.48 s); the heaving cylinder also writes `motion_history.csv`. The particle samples are `samples/<run>/flow_integrals.csv` every coupling interval and `samples/<run>/<cylinder>_transverse_x2D.csv` and `_x4D.csv`, velocity and vorticity on transverse lines at mid-span 2 and 4 D behind each cylinder every 0.144 s. FVM and particle fields are written every 0.192 s from the start, 575 frames, for the contour plots and the animations, with a coupled backup every tenth frame.
