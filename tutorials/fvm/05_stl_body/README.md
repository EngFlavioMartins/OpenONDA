# Flow around an STL body

## Problem

The Cartesian mesher builds a three-dimensional mesh around a body read from an STL file, and the FVM solver runs a short laminar flow around it. Start from this case to mesh your own geometry.

## Parameters

| Quantity | Value |
| --- | --- |
| Body | a $0.5\times1.0\times0.5$ m block centred at the origin |
| Domain | $-2\le x\le3$, $-1.5\le y\le1.5$, $-1\le z\le1$ m |
| Density; kinematic viscosity | 1 kg/m³; 0.01 m²/s |
| Inlet velocity | $(1,0,0)$ m/s |
| Time step; end time | 0.01 s; 0.2 s, twenty steps |

## Geometry and mesh

`geometry/object.stl` holds the body. `create_mesher()` in [setup.py](setup.py) declares the mesh ([mesh setup](../../../docs/user_guide/fvm_cases.md#mesh-setup)): the box domain and its patch names, a background cell size of 0.5 m, a refinement box of 0.25 m around the body and its wake ($-1.5\le x\le2$, $|y|\le0.75$, $|z|\le0.5$ m) and 0.25 m on the body surface. The mesher refines the octree until the requested sizes are met, so cells come out at the octree level just below each request; the slice below shows 0.125 m cells next to the body. The mesh has 8176 cells and is stored in `mesh/` on the first run.

To mesh another body, replace `geometry/object.stl` with a closed STL in metres, keep the patch name `body`, and size the domain and refinement box around it.

## Boundary and initial conditions

The inlet fixes the velocity, the outlet holds $p/\rho=0$, the four side faces are slip walls and the body is no-slip ([boundary conditions](../../../docs/user_guide/fvm_cases.md#boundary-conditions)). The flow starts from the inlet velocity everywhere.

## Models and numerics

The PIMPLE solver uses upwind convection, Gauss gradients, implicit Euler time stepping, one pressure corrector and a direct linear solver (`spsolve`). These settings favour robustness over accuracy for a quick check.

## Run

From this directory, on one CPU core, in under a minute:

```bash
./allrun.sh
paraview --state=postprocessing/paraview_state.py
```

`./allrun.sh` stops if `solution/` already holds a run; delete it with `./allclean.sh --all`. `./allcontinue.sh` resumes from the latest backup.

## Results

The ParaView state shows the cells and the velocity magnitude on the plane $z=0$, with the body surface.

## Limits

- Twenty steps show that the mesh and the boundaries work; they are far too short for a developed wake.
- Upwind convection is first order; use the central scheme for a quantitative run.

## References

- None; the case demonstrates meshing and has no comparison data.
