# NACA 0012 airfoil

## Problem

Laminar flow past a NACA 0012 section at $Re_c=1000$. The case writes the airfoil surface as an STL, meshes it with the Cartesian mesher in a thin slab, and cuts the slab down to one cell across the span: a two-dimensional airfoil on an octree mesh. It measures the surface pressure and the forces.

## Parameters

| Quantity | Value |
| --- | --- |
| Chord; freestream | $c=1$ m; $U_\infty=1$ m/s at `ANGLE_OF_ATTACK_DEGREES` (0°) |
| Density; kinematic viscosity | 1 kg/m³; $10^{-3}$ m²/s, $Re_c=1000$ |
| Domain | $-5\le x\le15$ m, $-5\le y\le5$ m, the quarter chord at the origin; one cell of 0.1 m across the span |
| Time step; end time | 0.005 s at the start, adapted up to 0.02 s; 25 s |

## Geometry and mesh

`geometry/generate_surface.py` writes the NACA 0012 thickness distribution, 80 points along the chord, as a closed STL extruded over $\lvert z\rvert\le0.3$ m (`geometry/airfoil.stl`). `create_fvm_mesh()` meshes the slab $\lvert z\rvert\le0.25$ m around it, so the airfoil passes through both slab faces (`surface_may_cross_domain_boundary=True`), and `ExtrudedCartesianMesher` keeps one layer of cells, 0.1 m deep ([mesh setup](../../../docs/user_guide/fvm_cases.md#mesh-setup)). The mesh has 25,849 cells: 0.0156 m at the airfoil, 0.0625 m in the box $-1\le x\le3$, $\lvert y\rvert\le1$ m, and at most 0.5 m outside. The same construction gives the planar cylinder of the [coupled cylinder case](../../coupled_fvm_vpm/01_cylinder_shedding_flow/reference_flow/README.md).

## Boundary and initial conditions

The inlet fixes the freestream velocity, the outlet holds $p/\rho=0$, the top and bottom are freestream boundaries, the span faces are `empty` and the airfoil is no-slip ([boundary conditions](../../../docs/user_guide/fvm_cases.md#boundary-conditions)). The angle of attack turns the freestream, not the airfoil. The flow starts from the freestream.

## Models and numerics

The PIMPLE solver advances the laminar flow with one non-orthogonal corrector and a time step adapted to the Courant number, up to 0.02 s. The forces are made dimensionless with $\tfrac12\rho U_\infty^2c$ per unit span, and the pitching moment is taken about the quarter chord.

## Run

From this directory. The mesh takes under a minute and the run about 15 minutes on one CPU core.

```bash
./allrun.sh
paraview --state=postprocessing/paraview_state.py
```

`./allrun.sh` stops if `solution/` already holds a run; delete it with `./allclean.sh --all`. `./allcontinue.sh` resumes from the latest backup.

## Results

At 0° and $Re_c=1000$ the flow is steady: the coefficients stop changing after about 5 s. `samples/forces_history.csv` holds the forces and coefficients at every step. At the end of the run `postprocessing/surface_pressure.py` writes the surface pressure coefficient $C_p=(p-p_\infty)/(\tfrac12\rho U_\infty^2)$ along the airfoil, with $x/c$ from the leading edge, to `solution/surface_cp.csv`. The ParaView state shows the velocity magnitude around the airfoil beside the drag and lift histories. The drag coefficient settles at 0.125 and the lift coefficient at $-0.0008$, and the upper and lower surface pressures differ on average by $8\times10^{-4}$: the small asymmetry of the octree cells around the airfoil.

Set `ANGLE_OF_ATTACK_DEGREES` for a polar.

## Limits

- The octree cells are not symmetric about the chord, so a symmetric airfoil at 0° shows a small lift.
- Refine the cells at the airfoil and in the wake box before comparing the coefficients with other solutions.

## References

- None; at 0° the expected lift and pressure difference are zero by symmetry.
