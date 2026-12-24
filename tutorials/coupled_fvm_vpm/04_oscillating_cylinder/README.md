# Elastically mounted cylinder vibrating across the stream

## Problem

A no-slip circular cylinder on a spring across the stream vibrates freely in a uniform flow at $Re=1000$, where its wake is three-dimensional. The structure, Reynolds number, span and free-slip spanwise ends are those of the three-dimensional simulations of Zhao, Cheng, An and Lu (2014), whose table 1 gives the amplitude and frequency this case is compared with. Mishra, Bhardwaj and Thompson (2024) report a close amplitude for a slightly heavier cylinder. Martins and Avila (2019a, b) study the same kind of cylinder with damping and with two degrees of freedom. The fluid force on the wall drives the cylinder (`fvm.ElasticMount`); the FVM box and mesh ride with it, and vortex particles carry the outer wake. Both solvers are large-eddy simulations.

## Parameters

| Quantity | Value | Option |
| --- | --- | --- |
| Diameter $D$; freestream $U_\infty$ | 1 m; 1 m/s in $+x$ | |
| Density; kinematic viscosity | 1 kg/m³; $10^{-3}$ m²/s | |
| Reynolds number $U_\infty D/\nu$ | 1000 | |
| Mass ratio $m^*=4m/(\rho\pi D^2L)$; damping ratio $\zeta$ | 2; 0 | `--extra-damping START END RATIO` adds $\zeta$ between two times |
| Reduced velocity $U_r=U_\infty/(f_nD)$, $f_n=\frac{1}{2\pi}\sqrt{k/m}$ | 7, in the middle of the lower branch | `--reduced-velocity` |
| Span between free-slip planes | 9.6 m, the span of Zhao et al.; 2.04 m for short tests | `--span` |
| Wall layer, the distance over which the wall cells are kept | 0.15 $D$; on the 2.04 m span none, a shell of three cells | `--wall-layer` in $D$ |
| Near-wake cells, over $x\in[-0.75,2.4]\,D$ and $\pm1.2\,D$ about the axis | 0.03 $D$; on the 2.04 m span the 0.06 m interface cells | `--near-wake-cell` in $D$, 0.06 divided by a power of two |
| Momentum convection scheme | `lust` | `--convection-scheme` (`linear_upwind`, `limited_linear`) |
| FVM steps in one coupling interval of 0.05 s | 10 | `--fvm-substeps` |
| Residual of the interface data, relative to $U_\infty$, that ends the coupling iterations | $3\times10^{-5}$ | `--coupling-tolerance` |
| End time; statistics | 16 natural periods (112 s); the whole cycles after period 8 (56 s) | `--end-time` |

## Geometry and mesh

The mesh is a two-dimensional octree section through `geometry/cylinder_long.stl`, cells of 0.06 m refined in two levels to 0.015 m at the wall, or three levels to 0.0075 m on the 9.6 m span, extruded across the span in layers of 0.06 m: 34 layers on the 2.04 m span, 160 layers and 4,248,320 cells on the 9.6 m span. The FVM box spans $[-1.65,4.71]\times[-3,3]$ D about the cylinder axis. The particle spacing is 0.06 m and the particle domain $[-4,22]\times[-6,6]$ m about the box. On the 9.6 m span the wall cells reach 0.15 $D$ from the cylinder: the laminar boundary layer at $Re=1000$ is 0.04 $D$ thick at the stagnation point, 0.10 $D$ at 90 degrees and 0.14 $D$ at 135 degrees, and holds 5, 13 and 19 of them. Cells of 0.03 m fill the section where the separated shear layers roll up; the interface, the layers along the span and the particles keep 0.06 m. A run with another wall layer, near-wake cell, scheme or number of steps than the default of its span writes to `layer_<T>D/`, `near_<size>D/`, `scheme_<name>/` and `substeps_<number>/` below the span folder; the first two build their own mesh.

A run builds its mesh the first time and stores it in `mesh/`. The octree mesher takes hours for the wall layer and the near-wake cells of the 9.6 m span, so `geometry/section_wall_layer.npz` holds one layer of that mesh, 26,552 cells split 2:1 from the section of the 2.04 m span at the same cell sizes and regions. `python -m geometry.extrude_section` extrudes it across the span in about 6 minutes with 8 GB of memory, and `--mesh-file` runs on the result, as the published run does.

The box follows the [placement rules](../../../docs/user_guide/coupling.md#placement-rules): it starts 1.6 D ahead of the axis, its downstream face lies 4.7 D behind the axis, 1.5 recirculation lengths for a recirculation of 2.8 D, and its replacement region ends 3.8 D behind the axis. The side faces lie where the wake fluctuation $\sqrt{u_\mathrm{rms}^2+v_\mathrm{rms}^2}$, at points fixed in the moving box, stays below $0.2U_\infty$.

## Boundary and initial conditions

The cylinder is a no-slip wall. The span faces are free-slip planes in the FVM and slip planes of the particle induction (`vpm.SlipSlabInduction`). On the outer FVM faces the particles supply the normal velocity and the normal gradient of tangential velocity ([mixed boundary condition](../../../docs/theory/coupling.md#boundary-conditions)). An outflow fringe fades the vorticity over the last 12 m of the particle domain.

The stream starts at $0.3U_\infty$ and reaches $U_\infty$ with a quintic ramp over 6 s (`coupler.VelocityRamp`). An impulsive start at $U_\infty$ would kick the light cylinder to about $U_\infty/m^*$ in its first step; a start from rest would leave the coupling iterations and boundary checks without a velocity scale. A start-up vortex behind the cylinder breaks the wake symmetry. Its strength varies along the span with the wavelengths of the slip-plane modes nearest mode A and mode B (one and half a span on 2.04 m, 3.84 D and 1.01 D on 9.6 m), which starts the three-dimensional instability; a start uniform along the span would stay planar between the slip planes.

## Models and numerics

The FVM uses PIMPLE with three outer correctors, the WALE model, the LUST convection scheme and a step of 0.005 s, a wall Courant number of about 1.6 on the 9.6 m span; the coupling interval is 0.05 s, ten FVM steps. The coupler iterates each interval until the residual of the boundary data falls below $3\times10^{-5}$, at most 6 times. The published run used $10^{-5}$ up to $t=20$ s, before its averaging window, and this value from there on. The particles use the spectral eddy viscosity of the Kraichnan cusp on the diffusion lattice ([LES](../../../docs/theory/vpm.md)); its amplitude follows the energy that reaches the lattice cut-off in the particle wake, with the FVM replacement region and the solid left out. Before each regeneration the diffusion lattice is projected onto its divergence-free part (`gbd(solenoidal_projection=True)`, [GBD](../../../docs/theory/vpm.md)), which keeps the divergence error of the particles bounded over the wake transition.

The FVM mesh and the particle frame translate with the cylinder ([moving bodies](../../../docs/theory/coupling.md#moving-bodies)). Across the stream the cylinder obeys $m\ddot{y}+ky=F$, with the pressure and viscous force $F$ on its wall, integrated exactly over every FVM step with the force of the last accepted step ([moving meshes](../../../docs/theory/fvm.md#moving-meshes)), 1400 steps per natural period. At $m^*=2$ the body is only twice as heavy as its added mass, so an explicit force diverges; the mount takes the ideal added mass $\rho\pi D^2L/4$ as `added_mass`, which moves the added-mass reaction to the implicit side.

## Run

From this directory:

```bash
python -m geometry.extrude_section                       # mesh of the 9.6 m span, once
./allrun.sh --mesh-file mesh/section_span_9.6D_mesh.npz  # 9.6 m span, 24 FVM ranks
python setup.py --span 2.04                              # short test span, 8 FVM ranks
python -m postprocessing.validate
```

`./allrun.sh` runs from $t=0$ into `solution/` and `samples/`; `./allcontinue.sh` with the same options resumes the latest coupled backup. `--reduced-velocity` runs another $U_r$ into `ur_<U_r>/` below that. The 9.6 m span writes to `solution/span_9.6D/` and `samples/span_9.6D/`, the 2.04 m span to `solution/` and `samples/`. `python setup.py --span 2.04 --end-time 0.5 --compute-device cpu` runs a short check on the CPU. The 9.6 m span holds about 3.3 M particles, needs a GPU of 32 GB or more and takes several days. `--cores` sets the FVM ranks.

## Results

`python -m postprocessing.validate` computes the mean cross-flow amplitude $A_y/D$, $f_y/f_n$ and the rms lift over the whole cycles after period 8 and compares them with Zhao et al. in `reference_data/published_values.csv`: $A_y/D=0.600$ and $f_y/f_n=1.076$ in their table 1, where four meshes give 0.589 to 0.600 and 1.047 to 1.103, and $C_{L,\mathrm{rms}}\approx0.16$ read from their figure 13. It also prints the largest amplitude beside the 0.607 of Mishra et al. (figure 21, $m^*=2.546$) and the mean drag, which neither reports at this reduced velocity. `reference_data/martins_avila_2019_*.csv` hold the amplitudes of Martins and Avila (2019a) at $m^*=2.4$, $\zeta=0.5$ %, for context. It can follow a run while it writes. It also prints the phase of the lift and the energy balance of each cycle: the work of the lift minus the damper loss and the change of stored energy, which stays near zero when the structure receives the load that the flow reports.

A run writes `samples/forces_history.csv` (pressure and viscous forces, drag and lift coefficients) and `samples/motion_history.csv` (position, displacement and velocity of the axis) every 0.05 s; `samples/vpm_transverse_x2D.csv` and `_x4D.csv`, particle velocity and vorticity on mid-span lines fixed 2 D and 4 D behind the rest position of the axis, every 0.15 s; and `samples/flow_integrals.csv` every coupling interval. The 9.6 m span also writes `vpm_spanwise_x2D.csv` and `_x4D.csv`, lines along the span for the spanwise wavelengths. Fields are written every 0.2 s, on the 9.6 m span every 0.1 s from 56 s on, and backups every 2 s (1 s); the particles are solved in the frame of the cylinder and written in the inertial frame. `paraview --state=postprocessing/paraview_state.py` shows the FVM and particle vorticity around the moving box beside the lift, drag and displacement histories, and `python -m postprocessing.render_oscillating_cylinder_animation` makes a GIF of the last two natural periods in `media/`, or with `presentation` a video of all saved states.

## Limits

- The side faces must stay out of the swept wake: in a box of $\pm2D$ the cylinder sweeps its wake across a side face, the fluctuation there reaches $0.45U_\infty$ and the run stops with a `BoundaryMismatchError`.
- The 2.04 m span holds two wavelengths of mode B but fewer of the long mode-A wavelengths than the 9.6 m span.
- The separated shear layers are about 4 near-wake cells thick, and only 2 cells at the 0.06 m of the 2.04 m span. At 0.06 m their Kelvin-Helmholtz waves are 15 to 19 cells long, and `linear_upwind` damps them about as strongly as the viscosity; `lust` damps a quarter as much. The damping moves the vortex formation length and with it the phase of the lift and the amplitude.
- The particle and interface spacing of 0.06 m makes this a coarse LES of a flow that Zhao et al. compute without a turbulence model, with elements of 0.1 D along the span and 0.002 D at the wall.

## References

- Zhao, Cheng, An and Lu (2014). J. Fluids Struct. 50, 292-311. [doi:10.1016/j.jfluidstructs.2014.05.016](https://doi.org/10.1016/j.jfluidstructs.2014.05.016).
- Martins and Avila (2019a). Effects of the Reynolds number and structural damping on vortex-induced vibrations of elastically-mounted rigid cylinder. Int. J. Mech. Sci. 156, 235-249. [doi:10.1016/j.ijmecsci.2019.03.024](https://doi.org/10.1016/j.ijmecsci.2019.03.024).
- Martins and Avila (2019b). Three-dimensional CFD analysis of damping effects on vortex-induced vibrations of 2DOF elastically-mounted circular cylinders. Mar. Struct. 65, 12-31. [doi:10.1016/j.marstruc.2019.01.005](https://doi.org/10.1016/j.marstruc.2019.01.005).
- Mishra, Bhardwaj and Thompson (2024). J. Fluid Mech. 984, A12. [doi:10.1017/jfm.2024.145](https://doi.org/10.1017/jfm.2024.145).
