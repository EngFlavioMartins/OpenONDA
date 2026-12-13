# Finite-volume flow

The finite-volume method (FVM) solves constant-density incompressible flow on a static or rigidly moving mesh. Use it where walls, pressure and thin shear layers must be resolved. The tutorials teach it step by step:

| To learn | Start with |
| --- | --- |
| Periodic flow, time and convection schemes | [Taylor–Green vortex](../tutorials/fvm/01_taylor_green/README.md) |
| Wall-resolved laminar flow, skin friction | [Flat-plate boundary layer](../tutorials/fvm/02_boundary_layer/README.md) |
| Inlet/outlet flow, separation and reattachment | [Backward-facing step](../tutorials/fvm/03_backward_facing_step/README.md) |
| Bluff-body shedding, force coefficients | [Square cylinder](../tutorials/fvm/04_square_cylinder/README.md) |
| Meshing around an STL body | [STL body](../tutorials/fvm/05_stl_body/README.md) |
| Far-field boundaries, surface pressure | [NACA 0012 airfoil](../tutorials/fvm/06_naca0012_airfoil/README.md) |
| Moving meshes, prescribed body motion | [Oscillating cylinder](../tutorials/fvm/07_oscillating_cylinder/README.md) |
| LES, MPI parallel runs, grid studies | [Cube reference flow](../tutorials/coupled_fvm_vpm/02_cube_flow/reference_flow/README.md) |

## Physical model and units

The velocity $\mathbf{U}$ and kinematic pressure $q=p/\rho$ satisfy

$$
\frac{\partial\mathbf{U}}{\partial t}
+\nabla\cdot(\mathbf{U}\otimes\mathbf{U})
=-\nabla q+\nabla\cdot(\nu_\mathrm{eff}\nabla\mathbf{U}),
\qquad \nabla\cdot\mathbf{U}=0,
$$

with $\nu_\mathrm{eff}=\nu+\nu_t$. Set the density $\rho$ and molecular viscosity $\nu$ in `TransportConfig`; for a target Reynolds number use $\nu=U_\mathrm{ref}L_\mathrm{ref}/Re$. All inputs are SI:

| Quantity | Unit | Meaning |
| --- | --- | --- |
| `density` | kg/m³ | $\rho$; converts kinematic pressure and forces to Pa and N |
| `kinematic_viscosity` | m²/s | Molecular viscosity $\nu$ |
| `velocity` | m/s | Cell-centred $\mathbf{U}$ |
| `kinematic_pressure` | m²/s² | $q$; multiply by $\rho$ for pressure in Pa |
| `eddy_viscosity` | m²/s | Subgrid viscosity $\nu_t$ |
| `vorticity` | 1/s | $\boldsymbol{\omega}=\nabla\times\mathbf{U}$ |
| `time_step_size`, `end_time` | s | Time resolution and run duration |
| Mesh coordinates, cell sizes | m | Geometry |

## Setting up a case

One immutable `FVMCase` holds the mesh, the `Numerics`, the boundaries, the initial fields, the `RunPlan` and the output settings; `FVMSolver(case)` constructs and runs it:

```python
import numpy as np

from openonda import fvm

x = np.linspace(0.0, 2.0, 17)  # m, 16 cells along x and y
mesh = fvm.mesher.box_mesh_3d(x, x, np.array([0.0, 0.125]), empty_spanwise=True)

case = fvm.FVMCase(
    name="uniform-flow",
    directory="first-fvm-case",
    numerics=fvm.Numerics(
        time_step_size=1.0e-3,
        transport=fvm.TransportConfig(density=1.0, kinematic_viscosity=0.01),
        pimple=fvm.PimpleConfig(n_correctors=2),
    ),
    initial_conditions=fvm.InitialFields(velocity=(1.0, 0.0, 0.0)),
    run=fvm.RunPlan(end_time=0.1),
    output=fvm.Output(schedule=fvm.EverySteps(20)),
    mesh=mesh,
    boundaries=(
        fvm.BoundaryConfig.inlet("inlet", (1.0, 0.0, 0.0)),
        fvm.BoundaryConfig.outlet("outlet"),
        fvm.BoundaryConfig.slip("ymin"),
        fvm.BoundaryConfig.slip("ymax"),
        fvm.BoundaryConfig.empty("zmin"),
        fvm.BoundaryConfig.empty("zmax"),
    ),
)
with fvm.FVMSolver(case) as solver:
    solver.run()
```

`run()` writes the initial state, advances to `RunPlan.end_time` and writes the final state and a backup. A custom time loop calls `start_from("latest")`, then `advance()` per step; a driver that owns the clock, such as the coupler, passes the accepted time, `advance(time=...)`. Output, backups, samplers and log records take a schedule: `EverySteps(n)`, `EveryTime(interval)` or `FinalOnly()`.

## Mesh setup

`openonda.fvm.mesher` builds meshes in metres:

| Tool | Use |
| --- | --- |
| `box_mesh_3d(xs, ys, zs, hole_box=...)` | Rectilinear mesh from node coordinates, optionally with a box-shaped wall hole. `empty_spanwise=True` with one spanwise cell gives a 2-D model. |
| `coupling_box_mesh(...)` | Uniform box whose six sides form one coupling patch (FVM–VPM). |
| `CartesianMesher` | Octree mesh of a `BoxDomain` around closed `STLSurface` bodies, projected onto the surfaces. |
| `ExtrudedCartesianMesher` | Planar section of a `CartesianMesher` mesh, extruded through given span `levels`: body-fitted 2-D meshes. |

`CartesianMesher` refines with `BoxRefinement` regions and `PatchRefinement` on a named surface, and adds one automatic wrapper layer at walls. Cell sizes are $H/2^\ell$ with $H$ the background `max_cell_size`: a patch target selects the first size at or below the request, a box target a size strictly below it. `CartesianMesher.effective_cell_size(target)` previews the result. The [STL body](../tutorials/fvm/05_stl_body/README.md) shows a complete mesher; the [cylinder](../tutorials/coupled_fvm_vpm/01_cylinder_shedding_flow/README.md) shows an extruded body-fitted 2-D mesh.

`CartesianMesher` puts wall vertices on the sharp edges between surface patches and on the sharp edges that divide one surface into regions: edges across which the surface turns by more than 45°, such as the rim of a flat cap or the two edges of a blunt trailing edge. Until the wall projection each region is meshed as a patch of its own, so the wall faces follow its edges instead of cutting across them, also on a part thinner than one wall cell: a straight NACA 0018 section of 0.35 m chord and 0.2 m span with flat end caps and a flat 7.4 mm base at 95 % of the chord, pitched 17° and tilted 7° against the grid, meshes with 0.025 m wall cells.

Known limitation: a rounded edge is not sharp, and a sharp edge that does not divide the surface, such as the closed trailing edge of a wing whose sides also meet at its leading edge, is not captured. Where the body is thinner than about one wall cell at such an edge, wall faces cut across it and can leave fluid-cell centres inside the surface; the mesher then stops with "fluid-cell centres are inside the input surface by more than ...". The section above with a half-circle trailing edge of 3.7 mm radius leaves five centres inside with 0.025 m wall cells. Give such a part a blunt base with sharp edges.

The wall faces are flat chords of the surface, so where the surface curves within one wall cell (a leading edge whose radius is below the cell size, the corners of a blunt base) they lie slightly inside it, and a thin wall cell can have its centre between its wall face and the surface. `CartesianMesher(inside_centre_tolerance=0.15)` accepts such centres up to 0.15 of the finest cell size at that surface (its `PatchRefinement`, else `boundary_cell_size`, or a finer `BoxRefinement` overlapping it) and stops on deeper ones; `0` refuses every centre inside. `mesh_generation["cartesian_report"]` records, per surface under `surface_conformance`, how many centres were accepted (`accepted_inside_count`) and the deepest (`max_accepted_inside_depth`, m). The S826 blades of the wind turbine leave 13 centres 0–106 µm inside with 0.75 mm wall cells, at the leading edge (radius about 0.3 mm) and the corners of the root base.

A flat base narrower than the wall cells needs finer cells along it: the wall layer over it is then thinner than the distance the wall projection moves its wall vertices. The S826 blades of the [wind turbine](../tutorials/coupled_fvm_vpm/06_rotor_flow/README.md) take 0.75 mm cells over their whole surface and a flat base of 0.9 mm, 1.2 cells. Boxes of 0.75 mm cells over the leading and trailing edges only, with 1.5 mm cells between, meshed the blade that lies along a grid axis but not the blades turned by 120° and 240°: the box faces cross those blades obliquely, and the change of cell size along them left irregular wall edges. Keep a change of cell size off a thin body that is not aligned with the grid; the README lists the other failures and what fixed them.

For an FVM–VPM coupling, declare the outer faces as coupling patches: `BoxPatches.coupled("numericalBoundary")` for the whole box, or `BoxPatches(..., coupling=("numericalBoundary",))` when other faces carry other patches. Every coupling face, and every other box face that no surface crosses, is then meshed as an exact Cartesian plane, with undistorted axis-aligned cells at its faces, edges and corners. The mesher keeps the octree lattice it would place for the box, so the cells around the bodies are unchanged; an axis with an odd number of background cells grows outward by half a cell on each side to put its faces on that lattice. Surfaces must stay 8 background cells from a coupling face and must not cross it. `mesh_generation["coupling_box"]` records the checked geometry. The coupler logs the outer-cell geometry at start-up and warns if the outer patch is not coupling-grade.

A generated mesh is saved next to the case as `assets/<name>_mesh.npz` (with a `.vtu` copy for ParaView) and is never rebuilt unless asked for: a run reuses it while the mesher inputs (sizes, domain, refinements, surface files) are unchanged, also when a newer solver or other library versions would build it, and stops with a message when the inputs have changed. `OPENONDA_REMESH=1` in the environment rebuilds it. The solver checks cell volumes and closure on construction.

Refine wall-normal spacing where viscous shear matters; the [flat plate](../tutorials/fvm/02_boundary_layer/README.md) uses a stretched wall-normal grid.

## Boundary conditions

Every mesh patch needs a `BoundaryConfig` with the same name.

| Constructor | Physical condition | Tutorial |
| --- | --- | --- |
| `inlet(name, [U, V, W])` | Prescribed velocity, zero normal pressure gradient | [Backward-facing step](../tutorials/fvm/03_backward_facing_step/README.md) |
| `outlet(name, kinematic_pressure=0)` | Pressure datum, zero-gradient outflow velocity | [Square cylinder](../tutorials/fvm/04_square_cylinder/README.md) |
| `wall(name)` | Stationary no-slip wall | [Flat plate](../tutorials/fvm/02_boundary_layer/README.md) |
| `slip(name)` | Impermeable, shear-free boundary | [STL body](../tutorials/fvm/05_stl_body/README.md) |
| `freestream(name, [U, V, W])` | Far field split by the stream direction: upstream faces ($\mathbf{U}_\infty\cdot\mathbf{n}<0$) take the freestream velocity, downstream faces the pressure datum with zero-gradient outflow and the freestream on reverse flow | [Airfoil](../tutorials/fvm/06_naca0012_airfoil/README.md) |
| `cyclic(name, neighbour)` | Periodic pair; declare both directions | [Taylor–Green](../tutorials/fvm/01_taylor_green/README.md) |
| `empty(name)` | Span faces of a one-cell 2-D mesh | [Backward-facing step](../tutorials/fvm/03_backward_facing_step/README.md) |

A time-dependent inflow uses `VelocityRamp(initial=..., final=..., start_time=..., end_time=...)`, attached to patches through `FVMCase(velocity_boundaries=(VelocityBoundary(...),))`. With `normal_only=True` the ramp prescribes only the normal velocity, so a slip patch can carry a transient transverse inflow; the [cylinder reference](../tutorials/coupled_fvm_vpm/01_cylinder_shedding_flow/reference_flow/README.md) uses one to trigger shedding.

## Time and discretisation

| Setting | Options |
| --- | --- |
| `PimpleConfig(...)` | Transient PIMPLE: `n_correctors` pressure corrections per outer pass and `n_outer_correctors` nonlinear outer passes (one pass is PISO), with `velocity_relaxation`/`pressure_relaxation`. Each pressure correction updates the momentum prediction with the previous correction's velocity change (Issa 1986). |
| `DiscretizationConfig(time_scheme=...)` | `backward` (default, second-order BDF) or `euler_implicit` (first order). |
| `convection_scheme` | `upwind` (robust, dissipative), `central` (accurate when resolved, may oscillate), bounded `limited_linear` (default), `linear_upwind`, `lust`. |
| `gradient_scheme` | `lsq` (default) or `gauss`. |
| `Numerics(time_step_control=MaximumCourantTimeStep(maximum, maximum_time_step_size))` | Adapts the step to a Courant limit; physical-time output events are reached exactly, at their configured decimal times. |

`LinearSolverConfig` sets the momentum and pressure solver tolerances; the discrete operators are compiled with Numba. The BiCGStab momentum solve is preconditioned by a diagonal incomplete LU, $(D^*+L)\,D^{*-1}(D^*+U)$ with the original off-diagonal coefficients, as in OpenFOAM. It is rebuilt from the current matrix in one sweep and suits the diagonally dominant transient momentum matrices. It changes only the iterations, not the converged tolerance; the PETSc backend uses its own block-Jacobi preconditioner.

The default `momentum_tolerance=1e-9` converges each momentum predictor well below the discretisation error: on the cylinder reference a looser `1e-6` with `momentum_relative_tolerance=0.05` shifted the developed lift amplitude by 2.6 %, while DILU keeps the tight solve cheap. Repeat a case with finer cells and a smaller step before treating drag, shedding frequency or wall shear as converged; `fvm.update_grid_study` and `fvm.analyse_grid_study` estimate the discretisation error from a grid family, as in the [cube reference flow](../tutorials/coupled_fvm_vpm/02_cube_flow/reference_flow/README.md).

## Moving meshes

`MeshMotion` moves the whole mesh as one rigid body with a prescribed motion. Pass it as `FVMCase(mesh_motion=...)`:

```python
motion = fvm.MeshMotion(
    fvm.HeavingMotion(amplitude=0.2, frequency=0.165, direction=(0, 1, 0)),
    rotation_degrees=(0, 0, 5),  # optional initial placement of the mesh
)
```

`translation` and `rotation_centre`, the pivot of `rotation_degrees` in mesh coordinates, complete the optional initial placement.

The prescribed motion classes live in `openonda.core.kinematics` and are the same objects the VLM surfaces use (`fvm.HeavingMotion is vpm.HeavingMotion`); `ElasticMount` is in `openonda.fvm`; times are in s, angles of the initial placement in degrees, angular velocities in rad/s:

| Class | Motion |
| --- | --- |
| `StaticMotion()` | None |
| `TranslatingMotion(velocity)` | Constant velocity |
| `RotatingMotion(angular_speed, rotation_axis, rotation_centre, acceleration_time)` | Constant rotation about a fixed axis, optional sin² spin-up |
| `HeavingMotion(amplitude, frequency, phase, direction)` | $A\sin(2\pi ft+\phi)$ along `direction` (default z) |
| `PitchingMotion(amplitude_degrees, frequency, phase, rotation_axis, rotation_centre)` | $\theta_0\sin(2\pi ft+\phi)$ about a fixed pivot |
| `SmoothRampMotion(final_velocity, acceleration_time, start_time)` | Acceleration from rest with a sin² velocity ramp |
| `ManeuverMotion(velocity_function, angular_velocity_function, rotation_centre)` | Velocities given as functions of time |
| `CompositeMotion(components, rotation_centre)` | Sum of several motions about one pivot |
| `ElasticMount(mass, stiffness, damping, directions, patch_names, rotation_centre, initial_displacement, initial_velocity, added_mass)` | Body on linear springs and dampers, driven by the fluid force on its wall patches |

Closed-form motions place the mesh exactly; `ManeuverMotion` and `CompositeMotion` integrate their velocities with the interval-midpoint rule. The mesh as constructed is the configuration at the start time, and every rotation centre moves with the mesh.

`ElasticMount` is not prescribed: along each of its orthogonal `directions` the body obeys $m\ddot{x}+b\dot{x}+kx=\mathbf{F}\cdot\mathbf{d}$ with $\mathbf{F}$ the pressure and viscous force on `patch_names` (all walls when `None`). Each step the equation is integrated exactly with the force of the last accepted state (a staggered scheme, first order in the force), so halving the FVM step changes the trajectory only through the force lag; keep the step a small fraction of the natural period, as the [elastically mounted cylinder](../tutorials/coupled_fvm_vpm/04_oscillating_cylinder/README.md) does with 1200 steps per period. The fluid force holds the added-mass reaction $-m_a\ddot{x}$; lagged by one step, it multiplies the body acceleration by $-m_a/m$ per step, so the staggered scheme diverges for a body lighter than its added mass in the discrete flow. On a coarse planar cylinder at $m^*=2$ the velocity reached $0.6U_\infty$ in the first eight steps. `added_mass` $m_e$ moves that reaction to the implicit side, $(m+m_e)\ddot{x}+b\dot{x}+kx=F+m_e a_n$ with $a_n$ the body acceleration at the last accepted state: the two $m_e$ terms cancel to first order in the step, and the factor per step becomes $(m_e-m_a)/(m+m_e)$. Give the ideal added mass, $\rho\pi D^2L/4$ for a circular cylinder; the same planar cylinder then moved smoothly. The structural state (displacement, velocity and force) is saved with the backups, and `MotionSampler` records the displacement, position and velocity of the rotation centre and the angular velocity of any moving mesh. A `ForceSampler` also writes the power the fluid does on the body, `rotational_power` $=\mathbf{M}\cdot\boldsymbol{\Omega}$ about its moment centre, `translational_power` $=\mathbf{F}\cdot\mathbf{V}$ and their sum `power`, all zero on a static mesh; put the moment centre on the rotation axis for the shaft power of a rotor.

The equations are solved in the arbitrary Lagrangian–Eulerian form

$$
\frac{d}{dt}\int_{V}\mathbf{U}\,dV+\oint_{S}\mathbf{U}\,(\mathbf{U}-\mathbf{U}_\mathrm{m})\cdot d\mathbf{S}
=-\oint_{S}q\,d\mathbf{S}+\oint_{S}\nu_\mathrm{eff}\nabla\mathbf{U}\cdot d\mathbf{S},
\qquad \oint_{S}\mathbf{U}\cdot d\mathbf{S}=0,
$$

with the mesh velocity $\mathbf{U}_\mathrm{m}=\mathbf{V}+\boldsymbol{\Omega}\times(\mathbf{x}-\mathbf{c})$. A rigid mesh keeps every cell volume and its swept face fluxes sum to zero in each cell, so a uniform stream stays exactly uniform. Momentum is convected by the flux relative to the moving faces; continuity uses the absolute flux. Velocity and pressure are absolute-frame (inertial) quantities, as are the inlet, outlet and freestream values. Inflow and outflow faces of `inlet_outlet` patches are selected by the relative flux, the upstream and downstream sides of a `freestream` patch by the freestream velocity relative to the moving faces, and the Courant number is relative to the moving cells.

| Patch | On a moving mesh |
| --- | --- |
| `wall` | No-slip wall moving with the mesh; a configured wall velocity is added, rotated with the mesh |
| `slip` | Impermeable plane; when it moves along its normal it takes the mesh normal velocity and pushes the fluid with it, so bound an open stream with inlet and outlet patches instead |
| `empty` | Must stay in its plane: a 2-D mesh translates in-plane and rotates about the span axis |
| `cyclic` | The periodic pair moves together |

Volume output writes the moved mesh, and a `ForceSampler` moment centre moves with the mesh. Restarts restore the mesh position. The [oscillating cylinder](../tutorials/fvm/07_oscillating_cylinder/README.md) shows a complete case.

A far-field `freestream` boundary keeps its pressure split fixed while the stream relative to its faces keeps its direction, so wake vortices crossing a static far field do not switch it. When the far field moves with an oscillating body the relative stream turns with the motion; in still fluid it is the mesh motion itself, and the whole far field switches between inflow and outflow conditions every half period. The switching disturbs the forces. For a moving far field, prefer a fixed `inlet` upstream and a fixed-pressure outlet downstream, as in the [oscillating cylinder](../tutorials/fvm/07_oscillating_cylinder/README.md), or a fixed zero velocity on a distant boundary around a body oscillating in still fluid.

Converge each step with outer correctors around an accelerating body. With one pass, PISO neglects the neighbour-velocity corrections, which are not small where the wall cells are thin, $\nu\Delta t/\Delta y^2>1$; on a moving mesh the pass also lags the motion of the faces. For a cylinder oscillating in still fluid (Wang 1968, $\beta=300$, $KC=0.5$, 128×60 O-grid):

| Steps per period | Moving mesh, 1 pass | Fixed mesh in an oscillating stream, 1 pass | Either, 3 passes |
| --- | --- | --- | --- |
| 50 | 1.113 | 1.133 | 1.138 |
| 100 | 1.122 | 1.128 | 1.133 |
| 200 | 1.127 | 1.127 | 1.132 |

The table gives the added-mass coefficient; theory with the 15 D far field gives 1.133. Three outer passes converge the step (six give the same value to 0.02 %), and the converged added mass is second order in time and equal in both frames. A moving wall keeps `zero_gradient` pressure: its face flux is fixed by the wall velocity, and `fixed_flux_pressure` changes the added mass by less than 0.01 %. The FVM–VPM coupler follows translating and rotating meshes; see [moving bodies](coupling.md#moving-bodies).

### Deforming walls

`MeshMotion(deformation=fvm.MeshDeformation(...))` deforms wall patches and the cells around them on top of the rigid motion, for a swimming fish or a flexible wing. Each point $\mathbf{X}$ of the placed mesh moves to $\mathrm{pose}(\mathbf{X}+w(r)\,\mathbf{d}(\mathbf{X},t))$: $\mathbf{d}$ is the deformation field in mesh coordinates and $w$ blends it from 1 within `rigid_distance` of the deforming patches to 0 at `rigid_distance + blend_distance`, so the walls follow $\mathbf{d}$ exactly and the far mesh, outer boundary included, stays rigid. Use `StaticMotion()` for a body that only deforms:

```python
wave = fvm.TravellingWaveDeformation(
    length=1.0, amplitude_coefficients=(0.02, -0.0825, 0.1625),  # carangiform envelope
    wavelength=1.0, frequency=1.0, ramp_time=0.5, head=(-0.25, 0, 0),
)
motion = fvm.MeshMotion(
    fvm.StaticMotion(),
    deformation=fvm.MeshDeformation(wave, patches=("airfoil",), rigid_distance=0.02, blend_distance=0.6),
)
```

| Class | Deformation |
| --- | --- |
| `TravellingWaveDeformation(length, amplitude_coefficients, wavelength, frequency, ramp_time, head, axis, lateral, phase)` | Lateral wave $L(c_0+c_1\xi+c_2\xi^2)\sin(2\pi(\xi L/\lambda-ft)+\phi)$ along the body, $\xi$ from head to tail, started with a sin² ramp |
| `PulsatingDeformation(amplitude, frequency, centre, axis, phase, ramp_time)` | Uniform radial pulsation of a cylinder (`axis`) or sphere (`axis=None`) |
| `FunctionDeformation(displacement_function, velocity_function)` | $\mathbf{d}(\mathbf{X},t)$ and $\partial_t\mathbf{d}$ as Python functions of the points and time |

The geometry is recomputed from the moved points every step, in the deforming zone only: the faces with a moving point and the cells they bound; elsewhere the mesh keeps its placed geometry, moved rigidly with the pose. The least-squares gradient geometry is still recomputed over the whole mesh. The mesh flux of each face is the volume it sweeps as its points move on straight lines, combined with the coefficients of the time scheme (implicit Euler or BDF2), and the momentum time term uses the volume of each time level; the cell volume is that of the polyhedron bounded by the fan triangles of its faces. The swept fluxes of a cell then add up to its volume change to round-off (the space conservation law), and a uniform stream stays uniform on any deforming mesh. Wall faces move with the mean velocity of their points, with the normal component set to the swept flux, as OpenFOAM's `movingWallVelocity` does.

Each placement checks the cells: a non-positive volume, a cell compressed below 10 % of its initial volume, an inverted face or a wall cell whose centre crossed its wall stops the run with a message. Widen `blend_distance` to several times the largest displacement. Restarts continue a deforming run bit for bit, and partitioned runs take the geometry of their halo cells from the owning ranks. Cyclic patches work when the deformation is periodic across them. Elastically mounted deforming bodies are not supported yet. The FVM–VPM coupler takes deforming walls; see [deforming walls](coupling.md#deforming-walls).

## Turbulence and LES

The default `TurbulenceConfig.dns()` sets $\nu_t=0$, which the laminar tutorials use. For large-eddy simulation, set `Numerics(turbulence=...)` to one of:

| Model | Closure and default coefficients |
| --- | --- |
| `smagorinsky()` | $\nu_t=(C_s\Delta)^2\lvert S\rvert$, $C_s=0.17$ |
| `equilibrium_smagorinsky()` | Subgrid energy in local equilibrium, $C_k=0.094$, $C_e=1.048$ |
| `wale()` | $\nu_t=(C_w\Delta)^2\,(S^d_{ij}S^d_{ij})^{3/2}/\big[(S_{ij}S_{ij})^{5/2}+(S^d_{ij}S^d_{ij})^{5/4}\big]$, $C_w=0.325$ (Nicoud and Ducros 1999) |

Here $\lvert S\rvert=\sqrt{2S_{ij}S_{ij}}$, $\Delta=V^{1/3}$, and $S^d_{ij}=\tfrac12(g^2_{ij}+g^2_{ji})-\tfrac13\delta_{ij}g^2_{kk}$ is the traceless symmetric part of the squared velocity gradient $g$. All three models need a three-dimensional mesh; a mesh with `empty` patches is rejected. The Smagorinsky models have no wall treatment (no van Driest damping, no wall model): next to a wall $\nu_t$ follows the resolved strain of the wall-adjacent cell, so it stays finite where the viscous sublayer is resolved. $S^d$ vanishes in pure shear, so the WALE $\nu_t$ falls as the cube of the wall distance without damping; it does not vanish in a solid-body rotation ($\nu_t=(C_w\Delta)^2(2/3)^{1/4}\Omega$). $C_w=0.325$ is OpenFOAM's default; Nicoud and Ducros calibrate 0.55–0.60 on decaying isotropic turbulence. `tests/unit/test_wale.py` checks these properties. Refining the mesh changes both the resolved scales and the modelled viscosity. The [cube cases](../tutorials/coupled_fvm_vpm/02_cube_flow/README.md) use equilibrium Smagorinsky.

## Observations

Samplers in `FVMCase(samplers=Samplers((...)))` write to `samples/` on their `schedule` (default every step) and, with `initial=True` (default), at the initial state:

| Sampler | Output |
| --- | --- |
| `ForceSampler(patch_names, reference_velocity, reference_area, reference_length)` | Pressure and viscous forces, moments and coefficients $C_D=F_x/(\tfrac12\rho U^2A)$ |
| `LineSampler(start, end, n_points=...)` or `spacing=...` | Velocity, vorticity and pressure along a line, `samples/<name>.csv` |
| `SurfaceSampler(point, normal, bounds, spacing)` | The same fields on a planar grid with both bounds included, `samples/<name>_{step}.vts` |
| `YPlusSampler(patch_names)` | Wall $y^+$ statistics |

`fvm.compute_continuity_error` evaluates a global diagnostic from saved fields. Volume fields are written on `Output.schedule` to `solution/fvm/fvm_{step:06d}.vtu`, listed in `solution/fvm.pvd` for ParaView. On a moving mesh each frame also writes the wall patches where they are, as a small surface `solution/walls/walls_{step:06d}.vtp` (with a `patch_id` per face, the patch names in its field data) listed in `solution/walls.pvd`, so a body can be shown without loading the volume frames; restart backups go to `solution/fvm/fvm_{step:06d}.npz` on `Backup.schedule`; see [results](solution_layout.md).

## Parallel runs

Set `FVMCase(cores=N)`. The solver launches its own MPI workers, switches to PETSc linear algebra and partitions the mesh (cyclic cases keep a replicated mesh). Partitioning pays off on meshes of a few hundred thousand cells or more; small meshes run faster serially. A partitioned backup restarts only with the same core count.
