# NACA 4412 wing FVM reference at $10^\circ$ and $Re=1000$

This FVM-only case provides the reference for the [coupled wing](../README.md). The wing, freestream, viscosity, LES closure, time step and force normalization match the coupled case.

| Quantity | Value |
| --- | --- |
| Domain | $[-10.24,30.72]\times[-12.8,12.8]^2$ m |
| Mesh | $h$ = 0.03 m around the wing (`--cell-size 0.04` for the coarser grid), $h/2$ around the trailing edge and $h/4$ at its corners with the tips, coarsening through the wake; `--cores` sets the MPI ranks |
| Boundaries | Velocity inlet, zero-pressure outlet, freestream faces and slip spanwise faces |
| Time step; end time | adaptive, Courant number 0.9 (0.008 s initial, 0.04 s ceiling), as the coupled FVM; 48 s |

Inside the coupled FVM domain the cells are those of the coupled case: both meshes lie on one lattice with the same refinement boxes, and the box holds the same 1,245,536 cell centres in both. They coincide except in the outermost layer at the coupling faces, within 0.5 mm, and in 82 wall cells, within 7 mm, so both solvers resolve the wing and near wake on the same cells.

## Run

Run commands from this directory.

```bash
./allrun.sh
```

`./allcontinue.sh` resumes the latest accepted backup. `python -m postprocessing.validate` in the case folder compares the forces with the coupled case.
