# Learning with the tutorials

The tutorials are the main way to learn OpenONDA. As in OpenFOAM, each case is a small, self-contained directory that sets up one physical problem. Run it as it is, open it in ParaView with its state and compare with its README, then change it. Work through them roughly in the order below; each step adds a few new solver features. The case directories are under `tutorials/fvm`, `tutorials/vpm` and `tutorials/coupled_fvm_vpm`.

## Anatomy of a case

```text
case/
├── setup.py        physical constants, mesh or particles, solver settings
├── allrun.sh       run the case (and its variants); stops if an earlier run is there
├── allcontinue.sh  resume from the latest backup
├── allclean.sh     --case_name <name>: delete solution/<name>/ and samples/<name>/;
│                   --all: delete solution/ and samples/
├── geometry/       surfaces (STL) and the scripts that build them
├── reference_data/ published or measured values the case is compared with
├── postprocessing/ validate.py, ParaView state, video render
├── media/          GIFs shown in the README
├── initial_conditions.py  particle sets of the VPM cases without a body
├── mesh/           stored FVM mesh, built on the first run (not in git)
└── README.md       Problem, Parameters, Geometry and mesh, Boundary and initial
                    conditions, Models and numerics, Run, Results, Limits, References
```

`setup.py` begins with the physical inputs in SI units: lengths in m, velocities in m/s, kinematic viscosity in m²/s, times in s. Below them, one function builds the solver configuration, and the last lines run it. To make your own variant, copy the directory and edit the constants:

```bash
cp -r tutorials/vpm/02_flat_plate ~/plate && cd ~/plate
./allrun.sh && paraview --state=postprocessing/paraview_state.py
```

When checking convergence, refine the spacing and the time step together. Results go to `solution/` and `samples/`; see [saved results](solution_layout.md), [continuation](continuation.md) and [visualization](visualization.md).

## FVM: viscous flow on a mesh

| Case | Physics | You learn |
| --- | --- | --- |
| [Taylor–Green vortex](../../tutorials/fvm/01_taylor_green/README.md) | Decaying periodic vortices; exact solution | Cyclic boundaries, time and convection schemes, numerical dissipation |
| [Flat-plate boundary layer](../../tutorials/fvm/02_boundary_layer/README.md) | Laminar flat plate; Blasius theory | Stretched wall grids, inlet/outlet/wall, skin friction |
| [Backward-facing step](../../tutorials/fvm/03_backward_facing_step/README.md) | Backward-facing step | Separation, reattachment, adaptive time step |
| [Square cylinder](../../tutorials/fvm/04_square_cylinder/README.md) | Square-cylinder shedding | Force coefficients, Strouhal number |
| [STL body](../../tutorials/fvm/05_stl_body/README.md) | Flow around an STL body | Octree meshing, refinement regions, slip walls |
| [NACA 0012 airfoil](../../tutorials/fvm/06_naca0012_airfoil/README.md) | Laminar NACA 0012 section at $Re=1000$ | A planar mesh cut from an octree slab, far-field boundaries, surface pressure |
| [Oscillating cylinder](../../tutorials/fvm/07_oscillating_cylinder/README.md) | Cylinder heaving across a stream at $Re=100$ | Moving meshes, prescribed motion, lock-in |

## VPM and VLM: vortex particles and lifting surfaces

| Case | Physics | You learn |
| --- | --- | --- |
| [Lamb–Oseen vortices](../../tutorials/vpm/01_lamb_oseen_vortex/README.md) | Viscous vortex, dipole and merger | Building particle fields; CS, RWM, DVH and GBD diffusion |
| [Flat plate](../../tutorials/vpm/02_flat_plate/README.md) | Inclined flat plate | Lifting surfaces, startup loads, wake shedding, moving frames |
| [Tandem heaving wings](../../tutorials/vpm/03_heaving_wings/README.md) | Two heaving and pitching wings of aspect ratio 4, $St=0.4$ | Prescribed motion, wake–wing interaction, phase between the wings |
| [Wind turbine](../../tutorials/vpm/04_rotor_flow/README.md) | NTNU Blind Test model turbine at $\lambda=6$ | Rotating blades, power, thrust and wake traverses against measurements and the coupled rotor |
| [Quadcopter](../../tutorials/vpm/05_quadcopter/README.md) | Four rotors in climb | Interacting rotor wakes, the Winckelmans kernel |
| [Interacting vortex rings](../../tutorials/vpm/06_vortex_ring_interactions/README.md) | Leapfrogging and head-on colliding rings at $Re_\Gamma=2\times10^4$ | Grid-based diffusion without and with the spectral-cusp LES, energy budgets, spectra, sub-grid dissipation, velocity-gradient statistics |

## Coupled FVM–VPM

| Case | Physics | You learn |
| --- | --- | --- |
| [Cylinder wake](../../tutorials/coupled_fvm_vpm/01_cylinder_shedding_flow/README.md) | Laminar shedding at $Re=150$ | Coupling setup, planar flow with one particle layer, outflow fringes, a sensitivity study |
| [Cube wake](../../tutorials/coupled_fvm_vpm/02_cube_flow/README.md) | Separated flow at $Re=1000$ | Three-dimensional coupling, LES in both solvers |
| [NACA 4412 wing](../../tutorials/coupled_fvm_vpm/03_naca4412_flow/README.md) | Finite cambered wing at $10^\circ$ and $Re=1000$ | An analytical STL body, incidence from the freestream direction, trailing vortices through an outflow fringe, wind-axis forces |
| [Elastically mounted cylinder](../../tutorials/coupled_fvm_vpm/04_oscillating_cylinder/README.md) | Three-dimensional vortex-induced vibration across the stream at $Re=1000$ | A body driven by the fluid force, a moving FVM domain, particles in the moving frame, a ramped start, LES in both solvers |
| [Vibrating tandem cylinders](../../tutorials/coupled_fvm_vpm/05_vibrating_tandem_cylinders/README.md) | Two cylinders 5 D apart at $Re=300$, the downstream one on a spring | Two FVM domains sharing one particle wake, one of them driven by the fluid force |
| [Revolving wing](../../tutorials/coupled_fvm_vpm/06_revolving_wing/README.md) | A flat plate at $45^\circ$ and $Re=1500$ starting from rest in still fluid | One rotating FVM box, no freestream, a spin-up defined in the case |
| [Swimming fish](../../tutorials/coupled_fvm_vpm/07_swimming_fish/README.md) | A tethered fish-like body with a carangiform wave at $Re=300$ | A deforming wall, the motion check before a run, a boundary layer resolved on a deforming mesh, thrust and power at the Strouhal number of self-propulsion |
| [Flapping bat](../../tutorials/coupled_fvm_vpm/08_flapping_bat/README.md) | A bat-like flyer with flapping, folding and twisting wings at $Re=1000$ | Wings that flap about hinges on a deforming mesh, how wide the blending of the deformation must be, lift and drag over the stroke |
| [Swimming mesosaur](../../tutorials/coupled_fvm_vpm/09_mesosaur_swimmer/README.md) | A tethered slender reptile with an anguilliform wave at $Re=300$ | A lofted body written as a closed surface, a wave that travels along the whole body |

Cases 01 to 03 have a `reference_flow/` subdirectory that solves the same flow with the FVM alone on a large domain; the cube reference also shows a grid-convergence study and MPI parallel runs. The later cases are compared with published simulations, listed in their `reference_data/published_values.csv`.

## Variants

Several cases run variants from one `setup.py`, listed one per line in `allrun.sh`: diffusion schemes (`python setup.py vortex gbd`), stretching schemes (`--variant dns_transposed`), stabilization mechanisms (`python setup.py les_stabilized`), plate angles (`--angle -5`), grid levels (`--name grid_h0045 -h 0.045`), or coupling parameters (`--box-margin 1.4`). Run a single variant by copying its line. Each variant writes and resumes its own results.
