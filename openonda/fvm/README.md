# Finite-volume solver

The public API is `from openonda import fvm`. The model and the schemes are in the
[FVM theory](../../docs/theory/fvm.md); boundary conditions, output and parallel runs are in the
[case guide](../../docs/user_guide/fvm_cases.md).

The implementation is organized by numerical task:

- `config/`: the case (`FVMCase`), numerical settings, boundary conditions,
  output and turbulence settings.
- `mesh/`: mesh generation, import, geometry, and partitioning.
- `fields/`: gradients and boundary-face values of the fields.
- `schemes/`: treatment of each boundary-condition type by the operators.
- `assemble/`: the momentum equation and its convection, diffusion and
  time-integration terms, and the sparse matrix assembly.
- `solve/`: the PIMPLE algorithm, the pressure equation, and linear solvers.
- `turbulence/`: subgrid-scale eddy-viscosity models.
- `core/`: the solver, its state, time stepping, and parallel execution.
- `io/`: backups, ParaView output, run logs and analysis files.
- `diagnostics/`: derived fields (Courant number, vorticity, forces, y+) and
  step records.
- `motion/`: motion of the whole mesh, prescribed (`MeshMotion` with a motion from
  `openonda.core.kinematics`) or elastically mounted (`ElasticMount`), and deforming walls.
- `sampling/`: force, y+, line and surface samplers.
- `coupling/`: field gathers and boundary-condition setters for the FVM–VPM coupler.
