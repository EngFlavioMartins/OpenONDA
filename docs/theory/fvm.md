# Finite-volume flow

The finite-volume method (FVM) solves constant-density incompressible flow on a static, moving or deforming mesh. Use it where walls, pressure and thin shear layers must be resolved. The tutorials teach it step by step:

| To learn | Start with |
| --- | --- |
| Periodic flow, time and convection schemes | [Taylor–Green vortex](../../tutorials/fvm/01_taylor_green/README.md) |
| Wall-resolved laminar flow, skin friction | [Flat-plate boundary layer](../../tutorials/fvm/02_boundary_layer/README.md) |
| Inlet/outlet flow, separation and reattachment | [Backward-facing step](../../tutorials/fvm/03_backward_facing_step/README.md) |
| Bluff-body shedding, force coefficients | [Square cylinder](../../tutorials/fvm/04_square_cylinder/README.md) |
| Meshing around an STL body | [STL body](../../tutorials/fvm/05_stl_body/README.md) |
| Far-field boundaries, surface pressure | [NACA 0012 airfoil](../../tutorials/fvm/06_naca0012_airfoil/README.md) |
| Moving meshes, prescribed body motion | [Oscillating cylinder](../../tutorials/fvm/07_oscillating_cylinder/README.md) |
| LES, MPI parallel runs, grid studies | [Cube reference flow](../../tutorials/coupled_fvm_vpm/02_cube_flow/reference_flow/README.md) |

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

## Time and discretisation

| Setting | Options |
| --- | --- |
| `PimpleConfig(...)` | Transient PIMPLE: `n_correctors` pressure corrections per outer pass and `n_outer_correctors` nonlinear outer passes (one pass is PISO), with `velocity_relaxation`/`pressure_relaxation`. Each pressure correction updates the momentum prediction with the previous correction's velocity change (Issa 1986). |
| `DiscretizationConfig(time_scheme=...)` | `backward` (default, second-order BDF) or `euler_implicit` (first order). |
| `convection_scheme` | `upwind` (robust, dissipative), `central` (accurate when resolved, may oscillate), bounded `limited_linear` (default), `linear_upwind`, `lust`. |
| `gradient_scheme` | `lsq` (default) or `gauss`. |
| `Numerics(time_step_control=MaximumCourantTimeStep(maximum, maximum_time_step_size))` | Adapts the step to a Courant limit; physical-time output events are reached exactly, at their configured decimal times. |

On a uniform grid of cell size $h$ with speed $U$, `linear_upwind` damps a convected wave of wavelength $\lambda=2\pi h/\theta$ at the rate $U(1-\cos\theta)^2/(2h)$, `lust` at a quarter of it and `central` not at all. Waves of 4, 6 and 8 cells decay by a factor $e$ after 2, 8 and 23 cells of travel. This exceeds the molecular rate $\nu k^2$ for every wave shorter than 12 to 17 cells once the cell Reynolds number $Uh/\nu$ is 30 or more, so at such cell sizes the scheme, not the Reynolds number, sets the smallest convected scales. The wall-refinement shell of the Cartesian mesher grades 2:1 (about three cells of each size), so a laminar boundary layer holds fewer cells than its thickness divided by the wall cell size.

`LinearSolverConfig` sets the momentum and pressure solver tolerances; the discrete operators are compiled with Numba. The BiCGStab momentum solve is preconditioned by a diagonal incomplete LU, $(D^*+L)\,D^{*-1}(D^*+U)$ with the original off-diagonal coefficients, as in OpenFOAM. It is rebuilt from the current matrix in one sweep and suits the diagonally dominant transient momentum matrices. It changes only the iterations, not the converged tolerance; the PETSc backend uses its own block-Jacobi preconditioner.

The default `momentum_tolerance=1e-9` converges each momentum predictor well below the discretisation error, and the preconditioner keeps this tight solve cheap. A looser solve, such as `1e-6` with `momentum_relative_tolerance=0.05`, changes the lift amplitude of a shedding cylinder by a few per cent. Repeat a case with finer cells and a smaller step before treating drag, shedding frequency or wall shear as converged; `fvm.update_grid_study` and `fvm.analyse_grid_study` estimate the discretisation error from a grid family, as in the [cube reference flow](../../tutorials/coupled_fvm_vpm/02_cube_flow/reference_flow/README.md).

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

`ElasticMount` is not prescribed: along each of its orthogonal `directions` the body obeys $m\ddot{x}+b\dot{x}+kx=\mathbf{F}\cdot\mathbf{d}$ with $\mathbf{F}$ the pressure and viscous force on `patch_names` (all walls when `None`). Each step the equation is integrated exactly with the force of the last accepted state (a staggered scheme, first order in the force), so halving the FVM step changes the trajectory only through the force lag; keep the step a small fraction of the natural period, as the [elastically mounted cylinder](../../tutorials/coupled_fvm_vpm/04_oscillating_cylinder/README.md) does with 1400 steps per period. The fluid force holds the added-mass reaction $-m_a\ddot{x}$; lagged by one step, it multiplies the body acceleration by $-m_a/m$ per step, so the staggered scheme diverges for a body lighter than its added mass in the discrete flow. `added_mass` $m_e$ moves that reaction to the implicit side, $(m+m_e)\ddot{x}+b\dot{x}+kx=F+m_e a_n$ with $a_n$ the body acceleration at the last accepted state: the two $m_e$ terms cancel to first order in the step, and the factor per step becomes $(m_e-m_a)/(m+m_e)$. Give the ideal added mass, $\rho\pi D^2L/4$ for a circular cylinder. The structural state (displacement, velocity and force) is saved with the backups, and `MotionSampler` records the displacement, position and velocity of the rotation centre and the angular velocity of any moving mesh. A `ForceSampler` also writes the power the fluid does on the body, `rotational_power` $=\mathbf{M}\cdot\boldsymbol{\Omega}$ about its moment centre, `translational_power` $=\mathbf{F}\cdot\mathbf{V}$ and their sum `power`, all zero on a static mesh; put the moment centre on the rotation axis for the shaft power of a rotor.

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

Volume output writes the moved mesh, and a `ForceSampler` moment centre moves with the mesh. Restarts restore the mesh position. The [oscillating cylinder](../../tutorials/fvm/07_oscillating_cylinder/README.md) shows a complete case.

A far-field `freestream` boundary keeps its pressure split fixed while the stream relative to its faces keeps its direction, so wake vortices crossing a static far field do not switch it. When the far field moves with an oscillating body the relative stream turns with the motion; in still fluid it is the mesh motion itself, and the whole far field switches between inflow and outflow conditions every half period. The switching disturbs the forces. For a moving far field, prefer a fixed `inlet` upstream and a fixed-pressure outlet downstream, as in the [oscillating cylinder](../../tutorials/fvm/07_oscillating_cylinder/README.md), or a fixed zero velocity on a distant boundary around a body oscillating in still fluid.

Converge each step with outer correctors around an accelerating body. With one pass, PISO neglects the neighbour-velocity corrections, which are not small where the wall cells are thin, $\nu\Delta t/\Delta y^2>1$; on a moving mesh the pass also lags the motion of the faces. For a cylinder oscillating in still fluid (Wang 1968, $\beta=300$, $KC=0.5$, 128×60 O-grid), the added-mass coefficient depends on the number of passes:

| Steps per period | Moving mesh, 1 pass | Fixed mesh in an oscillating stream, 1 pass | Either, 3 passes |
| --- | --- | --- | --- |
| 50 | 1.113 | 1.133 | 1.138 |
| 100 | 1.122 | 1.128 | 1.133 |
| 200 | 1.127 | 1.127 | 1.132 |

Theory with the 15 D far field gives 1.133. Three outer passes converge the step (six give the same value to 0.02 %), and the converged added mass is second order in time and equal in both frames. A moving wall keeps `zero_gradient` pressure: its face flux is fixed by the wall velocity, and `fixed_flux_pressure` changes the added mass by less than 0.01 %. The FVM–VPM coupler follows translating and rotating meshes; see [moving bodies](coupling.md#moving-bodies).

### Deforming walls

`MeshMotion(deformation=fvm.MeshDeformation(...))` deforms wall patches and the cells around them on top of the rigid motion, for a swimming fish or a flexible wing. Each point $\mathbf{X}$ of the placed mesh moves to $\mathrm{pose}(\mathbf{X}+w(r)\,\mathbf{d}(\mathbf{X},t))$: $\mathbf{d}$ is the deformation field in mesh coordinates and $w$ blends it from 1 within `rigid_distance` of the deforming patches to 0 at `rigid_distance + blend_distance`, so the walls follow $\mathbf{d}$ exactly and the far mesh, outer boundary included, stays rigid. Use `StaticMotion()` for a body that only deforms:

```python
wave = fvm.TravellingWaveDeformation(
    length=1.0,
    amplitude_coefficients=(0.02, -0.0825, 0.1625),  # carangiform envelope
    wavelength=1.0,
    frequency=1.0,
    ramp_time=0.5,
    head=(-0.25, 0, 0),
)
motion = fvm.MeshMotion(
    fvm.StaticMotion(),
    deformation=fvm.MeshDeformation(
        wave, patches=("airfoil",), rigid_distance=0.02, blend_distance=0.6
    ),
)
```

| Class | Deformation |
| --- | --- |
| `TravellingWaveDeformation(length, amplitude_coefficients, wavelength, frequency, ramp_time, head, axis, lateral, phase)` | Lateral wave $L(c_0+c_1\xi+c_2\xi^2)\sin(2\pi(\xi L/\lambda-ft)+\phi)$ along the body, $\xi$ from head to tail, started with a sin² ramp |
| `PulsatingDeformation(amplitude, frequency, centre, axis, phase, ramp_time)` | Uniform radial pulsation of a cylinder (`axis`) or sphere (`axis=None`) |
| `FlappingWingDeformation(frequency, flap_amplitude, hinge_offset, hinge_height, span, root_width, ramp_time, flap_phase, fold, fold_start, fold_phase, twist_amplitude, twist_phase, pitch_axis)` | Pair of wings mirrored about $y=0$ that flap about a shoulder hinge along $x$, fold towards the hinge (fraction `fold` of the span) and twist about a spanwise pitch axis; the body between the hinges stays at rest |
| `FunctionDeformation(displacement_function, velocity_function)` | $\mathbf{d}(\mathbf{X},t)$ and $\partial_t\mathbf{d}$ as Python functions of the points and time |

The geometry is recomputed from the moved points every step, in the deforming zone only: the faces with a moving point and the cells they bound; elsewhere the mesh keeps its placed geometry, moved rigidly with the pose. The least-squares gradient geometry is still recomputed over the whole mesh. The mesh flux of each face is the volume it sweeps as its points move on straight lines, combined with the coefficients of the time scheme (implicit Euler or BDF2), and the momentum time term uses the volume of each time level; the cell volume is that of the polyhedron bounded by the fan triangles of its faces. The swept fluxes of a cell then add up to its volume change to round-off (the space conservation law), and a uniform stream stays uniform on any deforming mesh. Wall faces move with the mean velocity of their points, with the normal component set to the swept flux, as OpenFOAM's `movingWallVelocity` does.

Each placement checks the cells: a non-positive volume, a cell compressed below 10 % of its initial volume, an inverted face or a wall cell whose centre crossed its wall stops the run with a message. Widen `blend_distance` to several times the largest displacement.

#### Checking a motion before a run

`fvm.check_mesh_motion(case)` and `openonda check-motion <case folder>` apply the prescribed motion to the mesh of a case over the start-up ramp and one cycle, without solving the flow, and report the worst value of each measure with its time and place. The geometry comes from the code a run uses, so a motion that passes here places the mesh the run will see. The flow is not solved, so the check does not say whether the flow solver converges on the moved cells, only that they are valid and well shaped.

| Measure | Soft limit (warning) | Hard limit (fail) |
| --- | --- | --- |
| Smallest cell volume over its initial volume | 0.3 | 0.1, the limit that stops a run |
| Cells of volume $\le 0$, inverted interior faces, wall cells crossed by their centre | | any |
| Largest non-orthogonality | 70° | 85° |
| Largest skewness (OpenFOAM's `checkMesh` definition) | 3 | 4 |
| Largest point travel per step over the smallest cell size around the point | 0.5 | 1 |
| Residual of the discrete space conservation law in a cell, over $V/\Delta t$ | $10^{-10}$ | $10^{-6}$ |
| Largest wall point travel per solver step | the coupling limit, when given | |

The report also lists the largest volume growth, the same measures on the undeformed mesh, and their history over the samples. `MotionLimits` changes the limits, `travel_limit` (in m per solver step) sets the wall travel a coupled case allows, and `raise_if_failed()` stops a script on a failing verdict. The check runs serially in a scratch folder, keeps the mesh in `mesh/` as a run does, and stores its report beside it as `mesh/<name>_motion_check.json`; an unchanged mesh, motion and setting reuses the stored report. A motion given by Python functions is always checked again, because a change inside a function cannot be detected. The command-line form takes `--set name=value` for the arguments of the case's `build_case` function, `--period`, `--samples`, `--json` and `--strict`. Restarts continue a deforming run bit for bit, and partitioned runs take the geometry of their halo cells from the owning ranks. Cyclic patches work when the deformation is periodic across them. Elastically mounted deforming bodies are not supported. The FVM–VPM coupler takes deforming walls; see [deforming walls](coupling.md#deforming-walls).

## Turbulence and LES

The default `TurbulenceConfig.dns()` sets $\nu_t=0$, which the laminar tutorials use. For large-eddy simulation, set `Numerics(turbulence=...)` to one of:

| Model | Closure and default coefficients |
| --- | --- |
| `smagorinsky()` | $\nu_t=(C_s\Delta)^2\lvert S\rvert$, $C_s=0.17$ |
| `equilibrium_smagorinsky()` | Subgrid energy in local equilibrium, $C_k=0.094$, $C_e=1.048$ |
| `wale()` | $\nu_t=(C_w\Delta)^2\,(S^d_{ij}S^d_{ij})^{3/2}/\big[(S_{ij}S_{ij})^{5/2}+(S^d_{ij}S^d_{ij})^{5/4}\big]$, $C_w=0.325$ (Nicoud and Ducros 1999) |

Here $\lvert S\rvert=\sqrt{2S_{ij}S_{ij}}$, $\Delta=V^{1/3}$, and $S^d_{ij}=\tfrac12(g^2_{ij}+g^2_{ji})-\tfrac13\delta_{ij}g^2_{kk}$ is the traceless symmetric part of the squared velocity gradient $g$. All three models need a three-dimensional mesh; a mesh with `empty` patches is rejected. The Smagorinsky models have no wall treatment (no van Driest damping, no wall model): next to a wall $\nu_t$ follows the resolved strain of the wall-adjacent cell, so it stays finite where the viscous sublayer is resolved. $S^d$ vanishes in pure shear, so the WALE $\nu_t$ falls as the cube of the wall distance without damping; it does not vanish in a solid-body rotation ($\nu_t=(C_w\Delta)^2(2/3)^{1/4}\Omega$). $C_w=0.325$ is OpenFOAM's default; Nicoud and Ducros calibrate 0.55–0.60 on decaying isotropic turbulence. `tests/unit/test_wale.py` checks these properties. Refining the mesh changes both the resolved scales and the modelled viscosity. The tutorials with an FVM LES use `wale()`, for example the [cube](../../tutorials/coupled_fvm_vpm/02_cube_flow/README.md).
