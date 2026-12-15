# Elastically mounted cylinder with two degrees of freedom

## Problem

A no-slip circular cylinder on equal springs in the streamwise and cross-flow directions vibrates freely in a uniform stream at $Re=1000$, where its wake is three-dimensional. The structure, Reynolds number and reduced velocity are those of the three-dimensional simulations of Verma and De (2022), whose table II gives the response this case is compared with. The fluid force on the wall drives the cylinder (`fvm.ElasticMount`); the FVM box and mesh ride with it, and vortex particles carry the outer wake. Both solvers are large-eddy simulations.

## Parameters

| Quantity | Value | Option |
| --- | --- | --- |
| Diameter $D$; freestream $U_\infty$ | 1 m; 1 m/s in $+x$ | |
| Density; kinematic viscosity | 1 kg/m³; $10^{-3}$ m²/s | |
| Reynolds number $U_\infty D/\nu$ | 1000 | |
| Mass ratio $m^*=4m/(\rho\pi D^2L)$; damping ratio $\zeta$ | 2; 0 | |
| Reduced velocity $U_r=U_\infty/(f_nD)$, $f_n=\frac{1}{2\pi}\sqrt{k/m}$ | 6 | `--reduced-velocity` |
| Span between free-slip planes | 2.04 m; 9.6 m for the span of Verma and De | `--span` |
| End time; statistics | 16 natural periods (96 s); the last 8 periods | `--end-time` |

## Geometry and mesh

The mesh is a two-dimensional octree section through `geometry/cylinder_long.stl`, cells of 0.06 m refined in two levels to 0.015 m at the wall, or three levels to 0.0075 m on the 9.6 m span, extruded across the span in layers of 0.06 m: 34 layers on the 2.04 m span, 160 layers and 1.96 M cells on the 9.6 m span. The FVM box spans $[-1.65,4.71]\times[-3,3]$ D about the cylinder axis. The particle spacing is 0.06 m and the particle domain $[-4,22]\times[-6,6]$ m about the box. Each mesh is built on the first run and stored in `mesh/`.

The box follows the [placement rules](../../../docs/user_guide/coupling.md#placement-rules): it starts 1.6 D ahead of the axis, and its replacement region ends 3.8 D behind the axis, past 1.14 recirculation lengths for recirculations up to 2 D. The side faces lie where the wake fluctuation $\sqrt{u_\mathrm{rms}^2+v_\mathrm{rms}^2}$, at points fixed in the moving box, stays below $0.2U_\infty$.

## Boundary and initial conditions

The cylinder is a no-slip wall. The span faces are free-slip planes in the FVM and slip planes of the particle induction (`vpm.SlipSlabInduction`), as in Verma and De. On the outer FVM faces the particles supply the normal velocity and the normal gradient of tangential velocity ([mixed boundary condition](../../../docs/theory/coupling.md#boundary-conditions)). An outflow fringe fades the vorticity over the last 12 m of the particle domain.

The stream starts at $0.3U_\infty$ and reaches $U_\infty$ with a quintic ramp over one natural period (`coupler.VelocityRamp`). An impulsive start at $U_\infty$ would kick the light cylinder to about $U_\infty/m^*$ in its first step; a start from rest would leave the coupling iterations and boundary checks without a velocity scale. A start-up vortex behind the cylinder breaks the wake symmetry. Its strength varies along the span with the wavelengths of the slip-plane modes nearest mode A and mode B (one and half a span on 2.04 m, 3.84 D and 1.01 D on 9.6 m), which starts the three-dimensional instability; a start uniform along the span would stay planar between the slip planes.

## Models and numerics

The FVM uses PIMPLE with three outer correctors, the equilibrium Smagorinsky model and a step of 0.005 s, or 0.0025 s on the 9.6 m span; the coupling interval is 0.05 s, ten or twenty FVM steps. The particles use the spectral eddy viscosity of the Kraichnan cusp on the diffusion lattice ([LES](../../../docs/theory/vpm.md)); its amplitude follows the energy that reaches the lattice cut-off in the particle wake, with the FVM replacement region and the solid left out. Before each regeneration the diffusion lattice is projected onto its divergence-free part (`gbd(solenoidal_projection=True)`, [GBD](../../../docs/theory/vpm.md)), which keeps the divergence error of the particles bounded over the wake transition.

The FVM mesh and the particle frame translate with the cylinder ([moving bodies](../../../docs/theory/coupling.md#moving-bodies)). Along each direction the cylinder obeys $m\ddot{x}+kx=F$, with the pressure and viscous force $F$ on its wall, integrated exactly over every FVM step with the force of the last accepted step ([moving meshes](../../../docs/theory/fvm.md#moving-meshes)), 1200 or 2400 steps per natural period. At $m^*=2$ the body is only twice as heavy as its added mass, so an explicit force diverges; the mount takes the ideal added mass $\rho\pi D^2L/4$ as `added_mass`, which moves the added-mass reaction to the implicit side.

## Run

From this directory:

```bash
./allrun.sh                       # 2.04 m span, 8 FVM ranks
python setup.py --span 9.6        # the span of Verma and De, 24 FVM ranks
python -m postprocessing.validate
```

`./allrun.sh` runs from $t=0$ into `solution/` and `samples/`; `./allcontinue.sh` resumes the latest coupled backup. `--reduced-velocity` runs another $U_r$ into `solution/ur_<U_r>/`, and `--span 9.6` into `solution/span_9.6D/`. `python setup.py --end-time 0.5 --compute-device cpu` runs a short check on the CPU. The 9.6 m span holds about 3.3 M particles and needs a GPU of 32 GB or more. `--cores` sets the FVM ranks.

## Results

`python -m postprocessing.validate` computes, over the latest whole cross-flow cycles, the response with the definitions of Verma and De, $A_y^*=[(y/D)_\max+\lvert(y/D)_\min\rvert]/2$ and the rms lift coefficient of the span, with $f_y/f_n$, $A_x^*$ and the mean drag, and compares them with `reference_data/published_values.csv`. It can follow a run while it writes.

| File | Content | Source |
| --- | --- | --- |
| `reference_data/published_values.csv` | $A_y^*$ and $C_{L,\mathrm{rms}}$ at $Re=1000$, $m^*=2$, $\zeta=0$, $U_r=6$ (grids 3 and 4); $A_y^*$ and $f_y/f_n$ at $m^*=2.546$; $A_x^*$, $\overline{C_D}$ and the frequency ratios at $Re=800$ | Verma and De (2022), table II (read directly), figures 11 and 22 (digitised, with the reading uncertainty in the file) |
| `reference_data/martins_avila_2019_low_re_zeta_0p5.csv` | $A_y^*$ against Re at $\mathrm{Re}=250V^*$, $m^*=2.4$, $\zeta=0.5$ %, for context | Martins and Avila (2019), table 5 and figure 12 (digitised by marker colour) |
| `reference_data/martins_avila_2019_medium_re_zeta_0p5.csv` | $A_y^*$ at $\mathrm{Re}=6400$ and 8300, for context | Martins and Avila (2019), table 5 |

A run writes `samples/forces_history.csv` (pressure and viscous forces, drag and lift coefficients) and `samples/motion_history.csv` (position, displacement and velocity of the axis) every 0.05 s; `samples/vpm_transverse_x2D.csv` and `_x4D.csv`, particle velocity and vorticity on mid-span lines fixed 2 D and 4 D behind the rest position of the axis, every 0.15 s; and `samples/flow_integrals.csv` every coupling interval. The 9.6 m span also writes `vpm_spanwise_x2D.csv` and `_x4D.csv`, lines along the span for the spanwise wavelengths. Fields are written every 0.2 s (0.1 s on the 9.6 m span) with a backup every tenth frame; the particles are solved in the frame of the cylinder and written in the inertial frame. `paraview --state=postprocessing/paraview_state.py` shows the FVM and particle vorticity around the moving box beside the lift, drag and displacement histories.

## Limits

- The side faces must stay out of the swept wake: in a box of $\pm2D$ the cylinder sweeps its wake across a side face, the fluctuation there reaches $0.45U_\infty$ and the run stops with a `BoundaryMismatchError`.
- The ends of the span are free-slip planes, not periodic; the 2.04 m span holds two wavelengths of mode B but fewer of the long mode-A wavelengths than the 9.6 m span.
- The particle and interface spacing of 0.06 m makes this a coarse LES of a flow that Verma and De resolve by DNS.

## References

- Verma and De (2022). Phys. Fluids 34, 103616. [doi:10.1063/5.0121944](https://doi.org/10.1063/5.0121944), [arXiv:2211.03307](https://arxiv.org/abs/2211.03307).
- Martins and Avila (2019). Int. J. Mech. Sci. 156, 235-249. [doi:10.1016/j.ijmecsci.2019.03.024](https://doi.org/10.1016/j.ijmecsci.2019.03.024).
