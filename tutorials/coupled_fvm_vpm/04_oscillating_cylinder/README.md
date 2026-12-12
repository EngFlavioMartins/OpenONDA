# Elastically mounted cylinder with two degrees of freedom

A no-slip circular cylinder on equal springs in the streamwise and cross-flow directions vibrates freely in a uniform stream at $Re=1000$, where its wake is three-dimensional. The structure, Reynolds number and reduced velocity are those of the three-dimensional simulations of Verma and De (2022), *Phys. Fluids* 34, 103616 ([doi:10.1063/5.0121944](https://doi.org/10.1063/5.0121944), [arXiv:2211.03307](https://arxiv.org/abs/2211.03307)), whose table II gives the response this case is compared with. The fluid force on the wall drives the cylinder (`fvm.ElasticMount`); the FVM box and mesh ride with it, and vortex particles carry the outer wake. Both solvers are large-eddy simulations.

| Quantity | Value |
| --- | --- |
| Diameter; freestream | 1 m; 1 m/s in $+x$ |
| Density; viscosity | 1 kg/m³; $10^{-3}$ m²/s, $\mathrm{Re}=1000$ |
| Structure | $m^*=4m/(\rho\pi D^2L)=2$, $\zeta=0$, equal springs in $x$ and $y$; $U_r=U_\infty/(f_nD)=6$ with $f_n=\frac{1}{2\pi}\sqrt{k/m}$, the natural frequency of the springs |
| Span | 2.04 m between free-slip planes |
| FVM domain | $[-1.6,3.2]\times[-3,3]$ m relative to the cylinder axis, extruded over the span |
| Cell and particle spacing | 0.06 m at the interface and across the span, 0.015 m at the wall; 255,952 cells |
| FVM step; coupling interval | 0.005 s; 0.05 s, ten FVM steps |
| Particle domain | $[-4,22]\times[-6,6]$ m relative to the box, outflow fringe over the last 12 m |
| End time; statistics window | 20 natural periods, 120 s; the last 12 periods |

## Physics and numerical model

The mesh is a two-dimensional octree section through the long cylinder, cells of 0.06 m refined in two levels to 0.015 m at the wall, extruded across the span in 34 layers of one interface cell. The span faces are free-slip planes in the FVM and slip planes of the particle induction (`vpm.SlipSlabInduction`), the spanwise ends of Verma and De; a span of 2 D holds two wavelengths of the mode-B streamwise vortices. The stream starts at $0.3U_\infty$ and reaches $U_\infty$ with a quintic ramp over one natural period (`coupler.VelocityRamp`): an impulsive start at $U_\infty$ would kick the light cylinder to about $U_\infty/m^*$ in its first step, and a start from rest would leave the coupling iterations and boundary checks without a velocity scale. The start-up vortex behind the cylinder breaks the wake symmetry; its strength varies along the span with wavelengths of one and half a span, which starts the three-dimensional instability: a start uniform along the span would stay planar between the slip planes.

The FVM uses the equilibrium Smagorinsky model and the particles the spectral eddy viscosity of the Kraichnan cusp on the diffusion lattice (`vpm.TurbulenceConfig.spectral_cusp()`, see [LES](../../../docs/vpm.md)). The cusp amplitude follows the energy that has reached the lattice cut-off in the particle wake; the FVM replacement region and the solid are left out of its estimate. Before each regeneration the diffusion lattice is projected onto its divergence-free part (`gbd(solenoidal_projection=True)`, [GBD](../../../docs/vpm.md)): without it the divergence error of the particles grew over the wake transition until stretching stopped the run at $t=24.8$ s.

The box follows the placement rule of the [coupling set-up](../../../docs/coupling.md#geometry-and-mesh): it starts 1.6 D ahead of the axis, the shortest inflow of the placement study, and its replacement region ends 2.3 D behind the axis, past 1.14 recirculation lengths for recirculations up to 2 D, and the side faces lie where the wake fluctuation $\sqrt{u_\mathrm{rms}^2+v_\mathrm{rms}^2}$ at points fixed in the moving box stays below $0.2U_\infty$. Because the box rides the cross-flow motion, the cylinder sweeps its own wake across the sides. A first run in a box of $\pm2D$ reached $A_y\approx0.8D$ with its wake turned to one side; the fluctuation on that side face rose to $0.45U_\infty$ and the run stopped at $t=20$ s with a `BoundaryMismatchError`. At $\pm3D$ the same wake gives at most about $0.2U_\infty$ on the faces.

The FVM mesh and the particle frame translate with the cylinder, as described in [moving bodies](../../../docs/coupling.md#moving-bodies). Along each direction the cylinder obeys $m\ddot{x}+kx=F$ with the pressure and viscous force $F$ on its wall, integrated exactly over every FVM step with the force of the last accepted step ([moving meshes](../../../docs/fvm.md#moving-meshes)), 1200 steps per natural period. At $m^*=2$ the body is only twice as heavy as its added mass, and the lagged force diverges within a few steps; the mount takes the ideal added mass $\rho\pi D^2L/4$ as `added_mass`, which moves the added-mass reaction to the implicit side. Verma and De run a span of 9.6 D; the shorter span here holds fewer of the long mode-A wavelengths.

## Reference data

The validation data are files in `assets/`, each with its source:

| File | Content | Source | How it was read |
| --- | --- | --- | --- |
| `assets/published_values.csv` | $A_y^*$ and $C_{L,\mathrm{rms}}$ at $\mathrm{Re}=1000$, $m^*=2$, $\zeta=0$, $U_r=6$ (grids 3 and 4); $A_y^*$ and $f_y/f_n$ at $m^*=2.546$; $A_x^*$, $\overline{C_D}$ and the frequency ratios at $\mathrm{Re}=800$, for context | Verma and De (2022), *Phys. Fluids* 34, 103616, [doi:10.1063/5.0121944](https://doi.org/10.1063/5.0121944), [arXiv:2211.03307](https://arxiv.org/abs/2211.03307): table II; figures 11 and 22 | table II read directly; figures digitised, with the reading uncertainty in the file |
| `assets/references/martins_avila_2019_low_re_zeta_0p5.csv` | $A_y^*$ against Re of the *Low Re, $\zeta=0.5\,\%$* set ($\mathrm{Re}=250V^*$, $m^*=2.4$, $C_A=1$, 3D URANS over a span of $\pi D$), for context | Martins and Avila (2019), *Int. J. Mech. Sci.* 156, 235–249, [doi:10.1016/j.ijmecsci.2019.03.024](https://doi.org/10.1016/j.ijmecsci.2019.03.024): points A1 and A2 of table 5 and figure 12 | table 5 read directly (`table5_*`); figure 12 digitised by marker colour (`fig12`) |
| `assets/references/martins_avila_2019_medium_re_zeta_0p5.csv` | $A_y^*$ of points B1 ($\mathrm{Re}=6400$) and B2 ($\mathrm{Re}=8300$) of the *Medium Re, $\zeta=0.5\,\%$* set, for context | Martins and Avila (2019), table 5 | read directly |

The comparison uses the definitions of Verma and De: $A_y^*=[(y/D)_\max+\lvert(y/D)_\min\rvert]/2$ and the rms of the lift coefficient on the span, over the statistics window. `python -m assets.validate` computes both, with $f_y/f_n$, $A_x^*$ and the mean drag, over the latest whole cross-flow cycles of the samples, so the comparison can be followed while the run writes.

## Run

Run commands from this directory.

```bash
./allrun.sh
```

`./allrun.sh` runs from $t=0$ into `solution/` and `samples/`; `./allcontinue.sh` resumes the latest accepted coupled backup. `python setup.py --end-time 0.5 --compute-device cpu` runs a short check on the CPU; the particle solver otherwise takes the GPU. `--reduced-velocity` runs another $U_r$ into `solution/ur_<U_r>/`. `python setup.py --span 9.6` runs the 9.6 D span of Verma and De into `solution/span_9.6D/`, on its own mesh of 160 layers and the grid of the short span (particles and interface cells of 0.06 m, a 0.015 m wall cell, an FVM step of 0.005 s): about 1.7 M FVM cells and 3.3 M particles, which need a GPU of 32 GB or more and with 24 FVM cores; its start-up vortex seeds the slip-plane modes nearest mode A and mode B (3.84 D and 1.01 D) in place of one and half a span, and it writes `samples/span_9.6D/vpm_spanwise_x2D.csv` and `_x4D.csv`, lines along the span 2 D and 4 D behind the rest position of the axis, for the spanwise wavelengths. Its fields are written every 0.1 s, 1,200 frames, for videos as smooth as the cube flow's. It needs about 4.6 times the memory, time and disk of the short span.

## Results

`paraview --state=assets/paraview_state.py` shows the FVM and particle vorticity around the moving box beside the lift, drag and displacement histories. The statistics come from the analysis of the run in `analysis/S2/`, written by [`part2_analysis/analyse.py`](../part2_analysis/analyse.py).

| File | Content |
| --- | --- |
| `assets/published_values.csv` | The published values with their conditions, source, table or figure, and how they were read |

A run writes `samples/forces_history.csv`, the pressure and viscous forces and the drag and lift coefficients of the span every 0.05 s; `samples/motion_history.csv`, the position, displacement and velocity of the cylinder axis every 0.05 s; `samples/vpm_transverse_x2D.csv` and `_x4D.csv`, particle velocity and vorticity on transverse lines at mid-span, fixed in the inertial frame 2 D and 4 D behind the rest position of the axis, every 0.15 s; and `samples/flow_integrals.csv`, the particle invariants every coupling interval. FVM and particle fields are written every 0.2 s from the start, 600 frames, for the contour plots and the animations, with a coupled backup every tenth frame. The particles are solved in the frame of the moving cylinder and written in the inertial frame, where the FVM writes its moving mesh.
