# Square cylinder

## Problem

A square cylinder in a uniform stream at $Re_D=100$ sheds a laminar von Kármán vortex street. The case computes the drag and lift histories and the Strouhal number, and compares them with published two-dimensional results. The three-dimensional flow past a cube, with LES, is the [coupled cube case](../../coupled_fvm_vpm/02_cube_flow/README.md).

## Parameters

| Quantity | Value |
| --- | --- |
| Side; freestream | $D=1$ m; $U_\infty=1$ m/s |
| Density; kinematic viscosity | 1 kg/m³; 0.01 m²/s, $Re_D=100$ |
| Domain | $-10\le x/D\le25$, $-10\le y/D\le10$, the cylinder centred at the origin; one cell across the span |
| Time step; end time | 0.02 s at the start, adapted up to 0.05 s; 120 s |

## Geometry and mesh

`geometry/mesh_square.py` builds a structured body-fitted grid ([mesh setup](../../../docs/user_guide/fvm_cases.md#mesh-setup)). Cells are uniform, 0.0625 m, in $-2\le x/D\le8$, $\lvert y/D\rvert\le2$, and stretch by a factor 1.10 outside this core.

## Boundary and initial conditions

The inlet fixes the velocity, the outlet holds $p/\rho=0$, the lateral boundaries $20D$ apart are slip walls (5 % blockage) and the cylinder is no-slip. The span faces are `empty` ([boundary conditions](../../../docs/user_guide/fvm_cases.md#boundary-conditions)). The flow starts from $(U_\infty,0.05U_\infty,0)$: the small cross-flow component breaks the symmetry and starts the shedding.

## Models and numerics

The PIMPLE solver advances the laminar flow with Gauss gradients and first-order implicit Euler time stepping, the time step adapted to the Courant number up to 0.05 s. The force coefficients use the frontal area $Db$, with $b$ the depth of the single cell. The Strouhal number $St=fD/U_\infty$ is the mean frequency of the upward zero crossings of the lift over the last third of the run.

## Run

From this directory, on one CPU core, in about half an hour:

```bash
./allrun.sh
python -m postprocessing.statistics
paraview --state=postprocessing/paraview_state.py
```

`./allrun.sh` stops if `solution/` already holds a run; delete it with `./allclean.sh --all`. `./allcontinue.sh` resumes from the latest backup.

## Results

The lift oscillation grows from $t\approx30$ s and reaches a constant amplitude, $C_L=\pm0.29$, at about 100 s. The ParaView state shows the vorticity beside the drag and lift histories. Over the last third of the run the mean drag coefficient is 1.540, 0.7 % above the published range, and $St=0.141$, inside it. `python -m postprocessing.statistics` prints these values and whether they fall inside the range. The reversed flow behind the cylinder reaches $x/D=2.8$ in the last frame.

## Limits

- Discard the start of the run when you average: shedding is fully developed only after about 100 s.
- The grid and time step are not checked for convergence here; reduce the cell size and the time-step limits together to do so.
- The slip walls give 5 % blockage; move them farther out to see their effect.

## References

| File | Content | Source |
| --- | --- | --- |
| `reference_data/square_cylinder_re100.csv` | Strouhal number and mean drag coefficient at $Re=100$ | Okajima (1982), *J. Fluid Mech.* 123, 379–398 (experiment, $St\approx0.14$); Sohankar, Norberg and Davidson (1998), *Int. J. Numer. Meth. Fluids* 26 ($St=0.146$, $C_D=1.48$); Sen, Mittal and Biswas (2011), *Int. J. Numer. Meth. Fluids* 67, 1160–1174 ($St=0.145$, $C_D=1.53$) |

The values were carried over with the case and not read again from the papers.
