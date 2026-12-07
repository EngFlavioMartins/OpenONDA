# NACA 0012 airfoil

Laminar flow past a NACA 0012 section at $Re_c=1000$. The airfoil surface is written as an STL by the case itself, meshed by the Cartesian mesher in a thin slab, and the slab is cut down to one cell across the span: a two-dimensional airfoil on an octree mesh. The case measures the surface pressure and the forces. See [mesh setup](../../../docs/fvm.md#mesh-setup), [boundary conditions](../../../docs/fvm.md#boundary-conditions) and [physical model and units](../../../docs/fvm.md#physical-model-and-units).

| Quantity | Value |
| --- | --- |
| Chord; freestream | $c=1$ m; $U_\infty=1$ m/s at `ANGLE_OF_ATTACK_DEGREES` (0°) |
| Density; viscosity | 1 kg/m³; $10^{-3}$ m²/s, $Re_c=1000$ |
| Domain | $-5\le x\le15$ m, $-5\le y\le5$ m, the quarter chord at the origin; one cell of 0.1 m across the span |
| Cells | 25,849; 0.0156 m at the airfoil, 0.0625 m in the box $-1\le x\le3$, $\lvert y\rvert\le1$ m, at most 0.5 m outside |
| Time step; end time | 0.005 s at the start, adapted up to 0.02 s; 25 s |

## Physics and numerical model

`create_airfoil_surface()` writes the NACA 0012 thickness distribution, 80 points along the chord, as a closed STL extruded over $\lvert z\rvert\le0.3$ m. `create_fvm_mesh()` meshes the slab $\lvert z\rvert\le0.25$ m around it, so the airfoil passes through both slab faces (`surface_may_cross_domain_boundary=True`), and `ExtrudedCartesianMesher` keeps one layer of cells, 0.1 m deep, whose span faces are `empty`. The same construction gives the planar cylinder of the [coupled cylinder case](../../coupled_fvm_vpm/01_cylinder_shedding_flow/reference_flow/README.md).

The inlet fixes the freestream velocity, the outlet holds $p/\rho=0$, the top and bottom are freestream boundaries and the airfoil is no-slip. The angle of attack turns the freestream, not the airfoil. The forces are made dimensionless with $\tfrac12\rho U_\infty^2c$ per unit span, and the pitching moment is taken about the quarter chord. At 0° and $Re_c=1000$ the flow is steady: the coefficients stop changing after about 5 s.

## Run

Run commands from this directory. The mesh takes a few minutes and the run about 15 minutes on one CPU core.

```bash
./allrun.sh
./allplot.sh
```

`./allrun.sh` stops if `solution/` already holds a run; delete it with `./allclean.sh --all`. `./allcontinue.sh` resumes from the latest backup.

## Results

![Drag and lift against time](figures/airfoil_forces.png)

![Surface pressure](figures/airfoil_surface_cp.png)

![Velocity magnitude](figures/airfoil_velocity.png)

`samples/forces_history.csv` holds the forces and coefficients at every step, and at the end of the run `setup.py` writes the surface pressure coefficient $C_p=(p-p_\infty)/(\tfrac12\rho U_\infty^2)$ along the airfoil, with $x/c$ from the leading edge, to `solution/surface_cp.csv`. At 0° the drag coefficient settles at 0.125 and the lift coefficient at $-0.0008$, and the upper and lower surface pressures differ on average by $8\times10^{-4}$: the small asymmetry of the octree cells around the airfoil.

Set `ANGLE_OF_ATTACK_DEGREES` for a polar. Refine the cells at the airfoil and in the wake box before you compare the coefficients with other solutions.
