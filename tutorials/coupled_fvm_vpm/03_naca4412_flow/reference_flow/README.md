# NACA 4412 wing FVM reference at $10^\circ$ and $Re=1000$

This FVM-only case provides the reference for the [coupled wing](../README.md). The wing, freestream, viscosity, LES closure, time step and force normalization match the coupled case.

| Quantity | Value |
| --- | --- |
| Domain | $[-10.24,30.72]\times[-12.8,12.8]^2$ m |
| Mesh | $h$ = 0.03 m around the wing (`--cell-size 0.04` for the coarser grid), $h/2$ = 0.015 m on the wing surface, $h/4$ = 0.0075 m on the first 20 % and the last 10 % of the chord, coarsening through the wake; `--cores` sets the MPI ranks |
| Boundaries | Velocity inlet, zero-pressure outlet, freestream faces and slip spanwise faces |
| Time step; end time | adaptive, Courant number 0.9 (0.008 s initial, 0.04 s ceiling), as the coupled FVM; 48 s |

Around the wing and in the near wake both cases use cells of $h$ on one lattice. At the wall the reference is finer than the coupled case, which has cells of $h$ on the wing, $h/2$ around the trailing edge and $h/4$ at its corners with the tips. The reference has about 5.6 million cells at $h=0.03$ m (an estimate; the mesher prints the exact number).

## Run

Run commands from this directory.

```bash
./allrun.sh
```

`./allcontinue.sh` resumes the latest accepted backup. `python -m postprocessing.validate` in the case folder compares the forces with the coupled case.
