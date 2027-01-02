# Changelog

User-visible changes to OpenONDA. Dates are release dates; unreleased changes are
listed at the top.

## Unreleased

### Added

- `fvm.ForceSampler(..., parts={name: function})` writes a row per part of a patch besides the whole
  patch, with the faces of a part chosen by a function of the face centres; `read_history(path,
  patch=...)` reads the rows of one patch or part.

### Removed

- `tutorials/vpm/06_vortex_ring_interactions`: `isolation_summary.py` and `render_isolation.py`, which
  belonged to a parameter study that the tutorial does not run.

### Changed

- Coupled tutorial `07_swimming_fish` is a tethered crevalle jack with dorsal, anal and forked tail
  fins and a carangiform travelling wave at Re 3000, compared fin by fin with published drag and
  power. An earlier mesh or run of this case does not fit the new setup.
- Coupled tutorial `08_flapping_bat` is a bat with arm and finger bones and a membrane whose joints
  follow a measured wing beat at Re 1000. The forces on the wings alone have their own row. An
  earlier mesh or run of this case does not fit the new setup.
- Coupled tutorial `09_mesosaur_swimmer`: the body has webbed hands and feet and published
  proportions, with cells of L/384 on the whole body, and the case runs at Re 1000 and St 0.85 for
  18 tail beats, for a longer wake. An earlier mesh or run of this case does not fit the new setup.
- Coupled tutorials `07_swimming_fish` and `09_mesosaur_swimmer` use the smallest FVM box that the
  motion of the mesh and the vorticity transfer allow: 2.8 instead of 3.4 and 1.0 instead of 1.7
  million cells. An earlier mesh or run of these cases does not fit the new boxes.
- Coupled tutorial `08_flapping_bat` solves the pressure once per corrector and takes five FVM steps
  of 0.0016 s per coupling interval; with two pressure solves the run diverged during the wing beat.
  Its motion check samples the start-up beat and one full beat instead of 40 instants of the run.
- A coupled run with a deforming body prepares its vorticity transfer more than twice as fast on one
  core: the nearest wall triangles give the wall distance and the side of the wall, also at edges
  and corners, and points far from the wall take their side next to it. The results agree to
  round-off.
- On several MPI ranks the root rank uses the cores of the waiting ranks for the wall queries of the
  particles and the transfer, and for the velocity that a deforming body induces on the outer FVM
  boundary, when `NUMBA_NUM_THREADS` is set to the number of cores before the start. Without this
  variable nothing changes; the results are the same in both cases.
- The prescribed deformation of a wall is evaluated once for each wall point, not at every corner of
  the wall triangles that share it, which takes about a sixth of the time. The wing motion of coupled
  tutorial `08_flapping_bat` is compiled too, which makes it ten times faster.
- The cells of the particle tree have one scale for all axes, so they stay close to cubes in a long
  wake. The FMM needs several times fewer cell pairs there, and runs that stopped with "FMM
  interaction lists exceed the safe i32 capacity" continue. Results change within the error of the
  tree sum, which is now the same for a long wake as for a compact cloud. Backups still load.

### Fixed

- A run on several MPI ranks stops with the error when one rank cannot write a frame, a sampler file
  or `performance.jsonl`. The other ranks waited for ever.
- A run on several MPI ranks ends when one rank fails on its own, while a solver is constructed,
  during a step of `run()` or in a loop of the case script: after five seconds that rank prints
  its error, and after five minutes it aborts the job. The metadata of the run then keep the
  status written last, as after a kill from outside. Before, only rank zero printed errors,
  and the other ranks waited for ever for the rank that had failed.
- `solution/fvm` may be a link to a folder on another drive.
- A coupled run no longer stops with "insufficient fluid-connected support" at a particle in the
  corner between a thin wing and a body. Where the smallest change of the deposit weights is not
  bounded, the solver takes one that favours the near nodes, which keeps the strength and the first
  moments. The log gives their number in one line per step, and
  `solution/coupler_diagnostics.jsonl` counts the particles with an expanded stencil and those
  without first moments (`gbd_wall_transfer`).
- `fvm.mesher` refused a valid mesh round a finely triangulated thin body with "fluid-cell centres
  are inside the input surface": the inside test missed small triangles that a ray grazes.

## 0.2.0 (2026-12-28)

### Known issues

- A run on several MPI ranks can wait for ever, instead of stopping with the error, when rank 0
  cannot write a file: the list of the frames of a moving mesh (`solution/fvm.pvd`), a sampler file
  while another sampler is due in the same step, or `performance.jsonl`. The usual cause is that
  `solution/fvm` alone is a link to another drive; link the whole case folder instead. The results
  written before are not affected.
- `tutorials/coupled_fvm_vpm/08_flapping_bat` can stop with "insufficient fluid-connected support"
  when a particle comes into the corner between a thin wing and the body.
- In `tutorials/coupled_fvm_vpm/05_vibrating_tandem_cylinders` the wake on the 12 D span repeats
  itself every 4 D along the span for a long time. The start-up disturbance has the wavelengths 4 D
  and 1 D only, so it repeats itself every 4 D, and nothing else breaks this pattern at the start.

### Added

- `fvm.mesher.plane_mesh`: a rectilinear mesh of one cell across the span whose patches the case
  names itself; `graded_nodes` gives its stretched coordinates and `write_stl` the STL file of a
  body that a script builds. The structured FVM tutorials use them; their meshes are unchanged.
- `openonda.gallery`: the frames, vorticity scale, curves, GIFs and videos of the tutorial
  animations. The particle tutorials 02 to 05 and the coupled tutorials 01 to 04 use it; their
  pictures are unchanged, and `--output` now names the video too.
- `openonda.vpm.vlm.geometry.trapezoidal_wing`: the surface of a flat, tapered and swept wing.
- `--end-time` and `--compute-device` in every particle tutorial, for a short test on a CPU.
- The vortex pairs of `tutorials/vpm/01_lamb_oseen_vortex` write their comparison with the exact
  dipole translation (`translation.csv`) and with the measured merger (`merger.csv`,
  `samples/experiment/`). `setup.py` takes `--end-time` and `--compute-device`.
- `openonda.signals`: `read_history` reads a sampled history, with one row per time after a
  restart, and `upward_crossings` gives the periods of a lift history or another signal.
- `openonda.coupler.postprocess`: the interface mismatch, the transfer errors and the wall time of a
  coupled run from its records, as the validation scripts print them.
- `openonda.vibration`: amplitude, lift phase and energy balance over the cycles of a body on a
  spring.
- `fvm.mesher.write_moved_stl` writes a scaled and shifted copy of an STL file, and
  `fvm.mesher.implicit_surface` the closed surface on which a field is zero.
- `FVMSolver.set_initial_velocity` also takes a function of the cell centres.
- `openonda.core.file_output.write_file_once`: a file that the MPI ranks of a run share, written by
  the first one.
- Deforming walls in the FVM solver: `fvm.MeshMotion(..., deformation=fvm.MeshDeformation(...))`
  with travelling-wave, pulsating and user-function deformations, on serial, partitioned and
  cyclic meshes, with restarts.
- Deforming walls in the FVM-VPM coupler: the particles see the deformed body, and the outer
  boundary data carry the flow of the moving wall.
- A deforming mesh recomputes the geometry of its deforming zone only, which makes each
  FVM step faster when the zone is a small part of the mesh.
- On a deforming mesh the `power` column of `ForceSampler` is the power the fluid does on the
  wall, deformation included.
- `fvm.ElasticMount(damping_schedule=[(start, end, ratio), ...])` adds damping ratio windows
  to an elastic mount. The schedule is not part of the restart digest, so a continued run may
  set or change it. Coupled tutorial `04_oscillating_cylinder` takes it as `--extra-damping`.
- Coupled tutorial `07_swimming_fish`: a tethered fish-like body with carangiform kinematics at
  Re 300.
- `fvm.FlappingWingDeformation`: a symmetric pair of wings that flap about a shoulder hinge,
  fold towards it and twist, for flapping flyers on a deforming mesh.
- `openonda.flow_render`: frames and a full-HD video of a coupled run with a deforming body, with
  the body as a shaded solid from the wall files, the wake as vorticity discs, an orbiting camera
  and a force inset; `pack` keeps only the drawn discs. Scripts
  `render_fish_animation.py`, `render_bat_animation.py` and `render_mesosaur_animation.py`.
- `openonda.flow_render` follows an FVM box that turns about the z axis (`Scene.box_angle`), reads
  a run in its own folder of `solution/` (`Scene.variant`) and can show the forces from the start
  of the run (`Scene.force_start`). The coupled revolving wing renders with
  `render_wing_animation.py`.
- `PatchRefinement(..., thickness=t)` keeps the wall cell size over the distance `t` from the
  surface, so a laminar boundary layer holds more than the 2 to 4 cells of the default shell.
  Zero (the default) leaves meshes and their stored specification unchanged. Coupled tutorials
  `04_oscillating_cylinder` and `05_vibrating_tandem_cylinders` take it as `--wall-layer`
  (in diameters); a layer writes to its own folder and mesh.
- Coupled tutorials `04_oscillating_cylinder` and `08_flapping_bat` take the momentum
  convection scheme as `--convection-scheme`; the defaults are `lust` and `linear_upwind`.
- Coupled tutorial `04_oscillating_cylinder` takes smaller cells where the separated shear layers
  roll up as `--near-wake-cell` (in diameters); they write to their own folder and mesh. It takes
  the number of FVM steps in a coupling interval as `--fvm-substeps`, the residual that ends the
  coupling iterations as `--coupling-tolerance` and a ready mesh as `--mesh-file`.
  `python -m geometry.extrude_section` builds the mesh of its full span from a stored section.
- Coupled tutorial `06_revolving_wing` takes the number of FVM steps in a coupling interval as
  `--fvm-substeps`.
- The coupled cylinder takes the number of FVM solves per coupling interval as
  `--coupling-iterations`, the residual that ends them as `--coupling-tolerance` and the
  downstream end of the particle domain as `--wake-end`; its reference takes `--domain-scale`.
  `python -m postprocessing.validate` gives the loads and errors of every run of its study.
- `--help` in every script of the coupled tutorials 01 to 03 and their reference flows.
- A case whose `mesh` is the path of its own stored mesh no longer writes that mesh again.
- `fvm.check_mesh_motion(case)` and `openonda check-motion <case>` apply the prescribed motion
  and deformation of a case to its mesh over a cycle without solving the flow, and report the
  smallest cell volume, non-orthogonality, skewness, inverted faces, the space conservation
  residual and the point travel per step, each with its worst time and place and a pass, warn
  or fail verdict.
- `fvm.RunAcceptanceLimits` and `fvm.MeshQualityConfig` can be imported from `openonda.fvm`.

### Removed

- Four presentation videos that no script of the repository makes: the cube panorama, the wing
  story, the vortex ring and the delta wing.
- The particle eddy-viscosity LES models (Smagorinsky and sigma) of the vortex
  particle method. The VPM runs without a subgrid model or with the spectral cusp LES.
  A backup written with a particle LES cannot be resumed; its unused LES settings
  are ignored when a backup of another model is resumed.
- `FVMSolver.state`, `FVMSolver.topology`, `FVMSolver.geometry` and `FVMSolver.state_revision`.
  Read the fields as `velocity`, `kinematic_pressure` and `volumetric_face_flux`, the connectivity
  as `mesh_data` and the geometry as `geo_data`.
- The scripts of the cube reference that repeated the grid study: every run of the study updates
  `solution/grid_study.md` with `fvm.update_grid_study`. The options `--frames` of the cube
  animation and the single picture of the wing animation are gone too.
- `FVMSolver.gather_velocity_field_into` and `gather_velocity_gradient_field_into`; use
  `gather_velocity_field` and `gather_velocity_gradient_field`.
- The entry `tapered_vortex_strength_l1` of `transfer` in `coupler_diagnostics.jsonl`. It was
  always zero.

### Changed

- `openonda.vpm.vlm.openvsp.load_degengeom_csv` is marked experimental: it has not been tried on a
  file that OpenVSP exported.
- The coupler rebuilds the transfer lattice of a deforming wall each coupling interval with the
  near-wall distance only, and reads the wall triangles of the mesh without a Python loop. For a
  wing of 130,000 wall faces the rebuild takes under a minute instead of eleven.
- The flow that a deforming solid induces on the outer boundary of a coupled FVM domain is
  summed over groups of wall triangles with their first moment, not over every triangle: a wall
  of 250,000 triangles takes about one second per evaluation instead of several minutes, with a
  velocity error below 1e-3 of the sheet velocity.
- The coupled cylinder, cube and wing tutorials and their reference flows use the WALE model in
  the FVM. The cylinder and its reference take `--closure dns` for a run without an LES model.
- The coupled cube and wing and their reference flows refine the wall: cells of `h/8` on the cube,
  `h/2` on the wing and `h/4` at its leading and trailing edges. Earlier meshes and runs differ.
- The coupled cube runs to 140 s, with statistics from 60 s, a fixed FVM step of 0.0025 s and a
  coupling interval of 0.04 s, and the coupled cube and wing use the solenoidal projection. The
  cube reference takes `--end-time`.
- The coupled cube and wing end their coupling iterations at a residual of 5e-5 instead of 1e-5.
- The study of the coupled cylinder runs other setups under new names, with the downstream face
  behind the recirculation region in every run, and adds the first estimate of the boundary data
  and the length of the particle wake. Its series with a ramped start runs to 120 s.
- The vorticity transfer moves a strength below the removal threshold to the nearest kept node
  of its fluid region when it has no kept neighbour. It no longer fills the FVM box with nearly
  empty particles, so a coupled run holds fewer particles. Backups resume unchanged.
- The diffusion lattice of a coupled run with a moving wall tests only the nodes and particles
  that can touch the wall. With two cylinders and 19 million nodes the wall mask takes 1 s
  instead of 49 s. The results are unchanged.
- The image field between slip planes takes its FFT windows from the extreme particle
  coordinates, a quarter of the host work per evaluation. The results are unchanged.
- Particle frames and backups are written faster, most of all between slip planes: the particle
  vorticity sums sources within 4.5 core radii with the source tree and only the slab images near
  each particle, and changes by less than 1e-5 of its largest value. A CUDA device takes 65536
  instead of 4096 targets at a time in it and in the velocity at target points.
- The vorticity transfer adds the images of a wide slip-plane slab about 20 times faster. The
  results are unchanged.
- The full span of the vibrating tandem cylinders gives the image field 14 GiB of GPU memory, so
  it is evaluated in one FFT block instead of four; a resumed run may take the new budget.
- A coupled run with a solid body starts faster: the first transfer measures the wall distance
  only where it sets the fluid weight, next to the wall. The results are unchanged.
- `openonda.plotting`: `set_publication_style`, `fit_y_label_margins`, `validate_figure`,
  `BODY_FONT_SIZE_PT` and the colormaps `openonda_blue`, `openonda_amber` and `openonda_signed`
  replace the `thesis_*` names, which remain as aliases.
- Tutorials keep their files in `geometry/`, `reference_data/`, `postprocessing/` and `media/`
  instead of `assets/`; helper scripts run as `python -m postprocessing.<name>`, and the
  ParaView states open with `paraview --state=postprocessing/paraview_state.py`.
- The documentation is split into `docs/user_guide/` and `docs/theory/`; the coupled-case
  placement rules are numbered in `docs/user_guide/coupling.md`, and the references are in
  `docs/theory/references.bib`.
- A resumed VPM run may raise the Gaussian-mesh size caps (`max_sources`,
  `max_query_points`) and memory budgets, and may move the Gaussian-mesh evaluation
  between CUDA and host FFTs.
- A resumed coupled run may change the coupling iteration tolerances.
- A resumed VPM run may raise `max_n_particles`.
- The velocity at target points (coupling faces, samples) takes about a fifth less time on a CPU.
  The treecode compiles its kernels for one vortex kernel and expansion order, which changes the
  last digits of its results: at most 3e-6 of the largest velocity, against an error of the
  method of 3e-4. Runs with the fast multipole method are unchanged at the particles.
- `vpm.VLMSolver` names its state in public attributes (`solved`, `coupled`, `last_forces`,
  `motions`, `surface_poses`, `wake_kernel`), and the fields of `vpm.VLMLattice` hold exactly the
  panels of the case, so the getters of the lattice are gone: read a field with `to_numpy()`. The
  loads change by round-off only, and backups resume unchanged.
- The fast multipole method reads less data back from the GPU in every Runge-Kutta stage. The
  run log names the "estimated induction workspace" for every induction method that has one.
- The full span of the coupled oscillating cylinder resolves its boundary layer (wall layer of
  0.15 D, near-wake cells of 0.03 D) and uses LUST, 10 FVM steps of 0.005 s in a coupling interval
  and a coupling residual of 3e-5 by default. The folder and the mesh of a run are named after the
  settings that differ from these.
- The vibrating tandem cylinders run to 20 natural periods (120 s) instead of 14, and save the
  fields of the full span over the last two. `validate` of both cylinder cases averages over all
  whole cycles after the first 8 natural periods. The full span holds up to 8 million particles
  and the coupled wing up to 9.5 million.
- The coupled cube, wing and vibrating tandem cylinders write coupled backups every 1.0, 0.8 and
  0.54 s, so a stopped run repeats less.
- The coupled revolving wing fades its acceleration out over 0.2 s at the end of the ramp
  (`--abrupt-ramp` ends it in one step), couples every 0.0125 s instead of 0.02 s so that no
  particle is put on the opposite face of the plate, and saves fields every 0.025 s
  (`--field-interval`). Runs with the fade-out write to `acceleration_<distance>c_rounded/`. Its
  coupling residual is 3e-5.
- The vortex ring tutorial gives its results at two spacings, and its analysis covers every run in
  `solution/`. The renders show the strongest vorticity along each line of sight instead of the
  particle groups, and `azimuthal_modes.csv` holds one row per time over all particles: after the
  rings touch, a group is no longer one ring. The animation compares the runs without and
  with the closure at one spacing and ends both sides at the same time.
- `vpm.VPMSolver.replace_vortex_particles` no longer takes `report_removal`, and
  `Particles.net_vortex_strength` is gone; sum `vortex_strength_cpu()` instead.
- A particle regularization checks its result before it changes the particles, so a rejected
  one leaves them untouched and no copy of the old state is kept in memory.
- The spectral-cusp closure transforms on all CPU threads of the run, which halves its time on
  four cores. The solenoidal projection returns its GPU memory after every step.
- The first grid diffusion step of a particle run on a CPU starts about 15 s sooner, because its
  remeshing kernel compiles in a fraction of a second. DVH diffusion takes less than half the time.
- A GBD regeneration that fills the last free particles while it adds nodes to keep the moments
  stops with the message to raise `max_n_particles`. It used to exchange nodes at the limit.
- A VPM run needs about 60 bytes less device memory per particle, and 36 bytes less again with
  `DirectInduction`. The particles are unchanged.
- `vpm.VPMSolver.flow_integrals` holds the integrals of the last output that needed them, in place
  of the properties `total_kinetic_energy`, `total_enstrophy`, `total_helicity`,
  `net_vortex_strength` and the others.
- The methods of `Particles` are called `add`, `replace`, `remove_all`, `remove_by_bounds` and
  `add_from_fields`; the methods of the solver keep their names. New particles take no
  `velocity_gradient` or `strain_rate`, which the next step evaluates.
- A VPM backup that does not fit the case is refused before anything of the solver changes, with
  all missing and unknown entries in one message.
- The flow integrals of more than 10,000 particles are found about seven times sooner: 8 instead of
  61 seconds for 500,000 particles of different core radii on four cores.
- The errors of a backup that does not fit the case, and of wrong settings, name the setting and the
  accepted values in one form.
- The disc renderer, the reduced point files and the video encoder of the tutorial animations
  live in `openonda.video`; `openonda.plotting` still offers their names.
- The WALE model evaluates its eddy viscosity about seven times faster on one core, and the
  Smagorinsky models three to four times. Results are equal to round-off.
- `ForceSampler` and `YPlusSampler` stop with the list of wall patches when `patch_names` holds a
  name that the mesh does not have; an unknown name was skipped before. `ForceSampler` accepts only
  positive reference values.
- An FVM sampler derives from `openonda.fvm.sampling.base.FVMSampler` and writes its own rows in
  `write(solver, directory)`, so a case can bring a sampler of its own.
- The first visualization frame of a mesh with polyhedra is prepared about eight times faster.
- The geometry, topology and quality checks of an FVM mesh are compiled: a mesh of 225,000 cells
  is ready in 0.3 instead of 2.1 seconds, and a deforming mesh updates faster at every step.
  `openonda.fvm.mesh.geometry.compute_mesh_geometry` replaces `compute_geometry`.
- `box_mesh_3d` stops when its coordinates do not increase strictly.
- The Cartesian mesher puts the wall vertices on the body about ten times faster: one second for
  58,000 cells, after 14 seconds of compilation in the first run, instead of 130 seconds. Meshes
  are the same.
- The findings of `fvm.check_mesh_motion` name only the harder of two exceeded limits, with the
  value, its time and the limit.
- The Cartesian mesher searches the surface, assigns the wall faces to patches and smooths them in
  compiled code: 8 instead of 69 seconds for 377,000 cells. Meshes are the same. The mesh report
  has no `recovery` record any more; its numbers were always equal.
- The Cartesian mesher builds its octree and first mesh four times faster (217,000 cells in 4
  instead of 17 seconds), and the automatic refinement by `min_cell_size` takes less than one
  instead of 24 seconds for a sphere with 30,000 cells. Meshes are the same.
- The Cartesian mesher smooths and untangles the cells three to twenty times faster. The
  meshes are the same.
- The Cartesian mesher adds the wall layer and divides the cells at the edges between walls about
  ten times faster: 4 instead of 38 seconds for 377,000 cells. Meshes are the same. The records of
  both steps in `mesh_generation` are `wrapper_layer` and `edge_extraction`, with plainer entries.
- The Cartesian mesher extrudes a section in compiled code. `mesh_generation` holds each setting
  and check of a mesh once: the sizes in `requested_sizes`, the quality and the surface checks in
  `cartesian_report`, and the slab of an extruded mesh in `source_workflow`.
- Settings of the linear solvers that do not fit the execution backend are refused before the mesh
  is made.
- An unknown patch name in a `gather_...` method or a boundary setter of `FVMSolver` raises a
  `KeyError` in partitioned runs too, instead of an empty field.
- `CoupledDomain` holds its boundary data as `boundary_data` and its corrections as `correction`
  and `previous_correction`; the records of a coupled run have the same names and values.
- The log of a vorticity transfer lists each quantity once. The rows on mapped particles, active
  nodes and the wall taper repeated others or were always zero.
- The reference flows of the coupled cylinder, cube and wing read the geometry of the coupled
  case; it is stored once.
- The JSON report of `openonda-verify-install` names the solvers `fvm`, `vpm` and `coupled`.

### Fixed

- A coupled run with a deforming body frees the wall surfaces of the past intervals at once. They
  stayed in memory until Python's garbage collector ran, which could take many intervals and tens
  of GB.
- A stored mesh is no longer refused when a case folder moves to a computer with another processor.
  The surface files that a case computes differed in their last digits there, which changed the key
  of the mesh. `fvm.mesher.write_stl`, `write_moved_stl` and the new `write_stl_text` keep a file
  that holds the same surface to round-off. A changed length of the fish body now replaces its
  surface file, which stayed as it was.
- A type checker reported errors in correct cases, because the hints of the particle samplers,
  `FVMCase.mesh`, `BoundaryConfig.inlet` and `vpm.Numerics` refused values that the solvers accept.
- `fvm.check_mesh_motion` and `openonda check-motion` returned the stored report after a change
  inside a Python function of the motion (`FunctionDeformation`, `ManeuverMotion`). Such a motion is
  now checked every time. The motion classes with parameters were not affected.
- The validation script of the coupled bat averages the lift and drag of the downstrokes and of the
  upstrokes over these strokes only. It integrated across the strokes in between, which moved the
  two means towards each other. Its `--plot` option works; it stopped with "text overlap".
- The animation of the coupled oscillating cylinder follows the present FVM domain and span. It moved
  the particles by the displacement of the cylinder, although they are saved in the inertial frame.
- The GIFs of the coupled cylinders show the flow without a GPU too, where the picture held the
  body and the box only; the time axis of the cylinder GIF ends with its last state.
- The solenoidal projection starts on macOS, which has no `os.sched_getaffinity`.
- On a turning FVM box the coupler reports the boundary mismatch and the iteration residual under
  the side of the box where they occur, and the largest mismatch in body axes. The side names
  followed the direction of a face at that instant and changed after a turn of 45 degrees; the
  values and the limits are unchanged.
- `SlipSlabInduction` over a `TreecodeInduction` left the images out of the velocity and gradient
  at the coupling faces and at sample points. Runs over a `FMMInduction` were not affected.
- A run between slip planes no longer stops with "finite sources inside physical slab" when
  round-off leaves a particle on or just past a plane: after a random walk, within a Runge-Kutta
  stage, or on a grid node in a plane, as in a slab an odd number of half cells wide.
- A coupled run no longer stops with `ZeroDivisionError` in its wall queries when the mesher has
  put two vertices of a wall face onto one surface point. Corners closer than 1e-10 of the wall
  size are one point, and the triangles without area between them are left out.
- A coupled run no longer stops with "Wall projection was lost at particle storage precision" at a
  concave stretch of wall. A particle that ends within the rounding of its stored position from the
  next wall facet moves a few micrometres further off. All other particles keep their positions.
- `subgrid_kinetic_energy_rate` of `flow_integrals.csv` includes the Gaussian cores of the
  particles, as the kinetic energy and enstrophy beside it do. Without them it exceeded the
  energy that the particles lose, by up to several times once the energy reaches the lattice
  cut-off. The solution does not depend on it. The rows that an earlier version wrote keep the
  old value; `energy_transfer.py` of the vortex ring tutorial gives their energy budget.
- The kinetic energy and enstrophy of regenerated particles no longer depend on where their
  lattice lies on the diagnostic grid. Between its nodes the deposit smoothed the smallest
  scales: up to 30 % of the enstrophy and 9 % of the energy of an under-resolved flow, and less
  than 0.2 % of a resolved one.
- The launchers of the coupled wing and its reference run the OpenONDA of the active environment
  instead of a fixed solver folder that replaced `PYTHONPATH`.
- `allcontinue.sh` of the cylinder reference also continues the runs without an LES closure.
- A partitioned FVM run no longer hangs when the boundary ghost values change on only some of the
  ranks, for example when a freestream or outlet face reverses its flux on one rank. All ranks now
  decide together whether the velocity and pressure gradients of a step are recomputed.
- A moving or deforming wall that overtakes a particle moves it back to the face it came from. On a
  body thinner than twice the travel of its walls in one coupling interval the particle was put on
  the opposite face, and the particle step was retried with ever smaller steps.
- A plane FVM case with `empty` planes on three or more MPI ranks conserves mass on the faces
  between the ranks. A rank that touched no other patch left out the old-time part of the
  Rhie-Chow flux, which changed the drag of an impulsively started cylinder by about 1 % after
  eight steps. Runs on one or two ranks, and runs with slip or periodic planes, were not affected.
- `LineSampler` and `SurfaceSampler` of the FVM solver follow a deforming mesh. They kept the
  interpolation of the first sample while the first and the last cell of the mesh stood still.
- A field that becomes infinite or not a number on one MPI rank stops all ranks of an FVM run with
  `NonFiniteSolutionError`. The error was raised on that rank only, and the others waited for it.
- The `.pvtu` files of a partitioned run with `Output(ghost_layers=0)` declare the number type
  that their pieces hold.
- A motion that moves the `empty` planes of a plane FVM case out of themselves stops all MPI ranks.
  Ranks without faces on these planes waited for the others.
- `fvm.check_mesh_motion` also stores its report for a rigid motion, so starting such a case on
  several MPI ranks does not check the motion again and stop.
- The Cartesian mesher keeps the edges and corners of its box when sides with a common edge share
  one patch. It rounded them off by up to one cell, unless the patch was a coupling patch. Meshes
  of boxes with a patch of their own on such sides do not change.
- A cell size that lies below an octree size by round-off no longer gives cells of half that size,
  and a surface may stay exactly eight background cells away from a coupling side.
- `ExtrudedCartesianMesher` accepts a source with a `cell_size_anchor` whose background cells are
  smaller than `max_cell_size`.
- In a partitioned run, a new boundary condition from the coupler left the ranks without faces of
  the patch with their old state number and derived fields, so that ranks could disagree about a
  gradient or a backup that all have to make together, and wait for each other for ever.
- A mesh quality limit or a boundary condition that fails on one rank stops all ranks with its
  message.
- A coupled run that continues from a backup equals the uninterrupted run. The first FVM step after
  a restart used a zero pressure gradient on the outer boundary, which changed the velocity by
  about 2e-5 of the free-stream speed.
- Several FVM domains whose bodies start to move in still fluid no longer stop with "the particle
  velocity is zero". One domain was not affected.
- `CoupledSolver.advance` without `start_from` gave the second FVM domain of the first interval a
  wrong end time.
- The final particle frame of a finished moving-mesh run that is started again lies in the
  inertial frame, as the other frames do.
- If the particle solver fails while it evaluates the boundary data after a transfer, all MPI ranks
  stop with its message, instead of waiting for five minutes.
