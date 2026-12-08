# Learning with the tutorials

The tutorials are the main way to learn OpenONDA. As in OpenFOAM, each case is a small, self-contained directory that sets up one physical problem. Run it as it is, compare its figures with those in its README (`allplot.sh` draws them again over the ones in git), then change it. Work through them roughly in the order below; each step adds a few new solver features. The case directories are under `tutorials/fvm`, `tutorials/vpm` and `tutorials/coupled_fvm_vpm`.

## Anatomy of a case

```text
case/
├── setup.py        physical constants, mesh or particles, solver settings
├── allrun.sh       run the case (and its variants); stops if an earlier run is there
├── allcontinue.sh  resume from the latest backup
├── allplot.sh      write the figures
├── allclean.sh     --case_name <name>: delete solution/<name>/ and samples/<name>/;
│                   --all: delete solution/, samples/ and figures/
├── assets/         geometry, initial conditions, plot scripts, ParaView state
└── README.md       the physics, the parameters and what to look for
```

`setup.py` begins with the physical inputs in SI units: lengths in m, velocities in m/s, kinematic viscosity in m²/s, times in s. Below them, one function builds the solver configuration, and the last lines run it. To make your own variant, copy the directory and edit the constants:

```bash
cp -r tutorials/vpm/02_vortex_ring ~/ring && cd ~/ring
./allrun.sh && ./allplot.sh
```

When checking convergence, refine the spacing and the time step together. Results go to `solution/` and `samples/`, figures to `figures/`; see [saved results](solution_layout.md), [continuation](continuation.md) and [visualization](visualization.md).

## FVM: viscous flow on a mesh

| Case | Physics | You learn |
| --- | --- | --- |
| [Taylor–Green vortex](../tutorials/fvm/01_taylor_green/README.md) | Decaying periodic vortices; exact solution | Cyclic boundaries, time and convection schemes, numerical dissipation |
| [Flat-plate boundary layer](../tutorials/fvm/02_boundary_layer/README.md) | Laminar flat plate; Blasius theory | Stretched wall grids, inlet/outlet/wall, skin friction |
| [Backward-facing step](../tutorials/fvm/03_backward_facing_step/README.md) | Backward-facing step | Separation, reattachment, adaptive time step |
| [Square cylinder](../tutorials/fvm/04_square_cylinder/README.md) | Square-cylinder shedding | Force coefficients, Strouhal number |
| [STL body](../tutorials/fvm/05_stl_body/README.md) | Flow around an STL body | Octree meshing, refinement regions, slip walls |
| [NACA 0012 airfoil](../tutorials/fvm/06_naca0012_airfoil/README.md) | Laminar NACA 0012 section at $Re=1000$ | A planar mesh cut from an octree slab, far-field boundaries, surface pressure |
| [Oscillating cylinder](../tutorials/fvm/07_oscillating_cylinder/README.md) | Cylinder heaving across a stream at $Re=100$ | Moving meshes, prescribed motion, lock-in |

## VPM and VLM: vortex particles and lifting surfaces

| Case | Physics | You learn |
| --- | --- | --- |
| [Lamb–Oseen vortices](../tutorials/vpm/01_lamb_oseen_vortex/README.md) | Viscous vortex, dipole and merger | Building particle fields; CS, RWM, DVH and GBD diffusion |
| [Vortex ring](../tutorials/vpm/02_vortex_ring/README.md) | Perturbed vortex ring | Stretching schemes, LES, state limits |
| [Vortex ring speed](../tutorials/vpm/03_vortex_ring_speed/README.md) | One Gaussian ring in still fluid | Translation speed against Saffman, remeshing when the cores have grown |
| [Flat plate](../tutorials/vpm/04_flat_plate/README.md) | Inclined flat plate | Lifting surfaces, startup loads, wake shedding, moving frames |
| [Heaving delta wings](../tutorials/vpm/05_delta_wing/README.md) | Two heaving wings | Prescribed motion, wake–wing interaction |
| [Wind turbine](../tutorials/vpm/06_rotor_flow/README.md) | Wind turbine | Rotating blades, power and thrust, LES wake, filament splitting |
| [Quadcopter](../tutorials/vpm/07_quadcopter/README.md) | Four rotors in climb | Interacting rotor wakes, the Winckelmans kernel |
| [Interacting vortex rings](../tutorials/vpm/08_vortex_ring_interactions/README.md) | Leapfrogging and head-on colliding rings at $Re_\Gamma=2\times10^4$ | Grid-based diffusion with LES against DNS, energy budgets, spectra, sub-grid dissipation, velocity-gradient statistics |

## Coupled FVM–VPM

| Case | Physics | You learn |
| --- | --- | --- |
| [Cylinder wake](../tutorials/coupled_fvm_vpm/01_cylinder_shedding_flow/README.md) | Laminar shedding at $Re=150$ | Coupling setup, planar flow with one particle layer, outflow fringes, a sensitivity study |
| [Cube wake](../tutorials/coupled_fvm_vpm/02_cube_flow/README.md) | Separated flow at $Re=1000$ | Three-dimensional coupling, LES in both solvers |
| [NACA 4412 wing](../tutorials/coupled_fvm_vpm/03_naca4412_flow/README.md) | Finite cambered wing at $10^\circ$ and $Re=1000$ | An analytical STL body, incidence from the freestream direction, trailing vortices through an outflow fringe, wind-axis forces |
| [Elastically mounted cylinder](../tutorials/coupled_fvm_vpm/04_oscillating_cylinder/README.md) | Three-dimensional vortex-induced vibration with two degrees of freedom at $Re=1000$ | A body driven by the fluid force, a moving FVM domain, particles in the moving frame, a ramped start, LES in both solvers |
| [Heaving and pitching airfoil](../tutorials/coupled_fvm_vpm/05_pitching_airfoil/README.md) | NACA 0012 heaving and pitching at $Re=1000$, three-dimensional | A heaving and turning FVM domain, coupling geometry in body coordinates, superposed motions |
| [Tandem cylinders](../tutorials/coupled_fvm_vpm/06_tandem_cylinders/README.md) | Two cylinders 5 D apart at $Re=500$, three-dimensional | Two FVM domains sharing one particle wake, optionally one of them heaving |
| [Wind turbine](../tutorials/coupled_fvm_vpm/07_rotor_flow/README.md) | NTNU Blind Test model turbine at $\lambda=6$, $Re_c\approx10^5$ at the tip | One FVM box turning with three meshed blades, blade surfaces lofted from a published planform and airfoil, power, thrust and wake traverses against wind-tunnel measurements |

Cases 01 to 03 have a `reference_flow/` subdirectory that solves the same flow with the FVM alone on a large domain; the cube reference also shows a grid-convergence study and MPI parallel runs. Cases 04 to 06 are compared with published three-dimensional simulations and the wind turbine with wind-tunnel measurements, each listed in its `assets/published_values.csv`.

## Variants

Several cases run variants from one `setup.py`, listed one per line in `allrun.sh`: diffusion schemes (`python setup.py vortex gbd`), stretching schemes (`--variant dns_transposed`), stabilization mechanisms (`python setup.py les_stabilized`), plate angles (`--angle -5`), grid levels (`--name grid_h0045 -h 0.045`), or coupling parameters (`--box-margin 1.4`). Run a single variant by copying its line. Each variant writes and resumes its own results.
