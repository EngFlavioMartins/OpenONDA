# Square cylinder

A square cylinder in a uniform stream at $Re_D=100$ sheds a laminar von Kármán vortex street. The case computes the drag and lift histories and the Strouhal number, and compares them with published two-dimensional results. See [physical model and units](../../../docs/fvm.md#physical-model-and-units), [mesh setup](../../../docs/fvm.md#mesh-setup) and [boundary conditions](../../../docs/fvm.md#boundary-conditions). The three-dimensional flow past a cube, with LES, is the [coupled cube case](../../coupled_fvm_vpm/02_cube_flow/README.md).

| Quantity | Value |
| --- | --- |
| Side; freestream | $D=1$ m; $U_\infty=1$ m/s |
| Density; viscosity | 1 kg/m³; 0.01 m²/s, $Re_D=100$ |
| Domain | $-10\le x/D\le25$, $-10\le y/D\le10$, the cylinder centred at the origin; one cell across the span |
| Cells | uniform 0.0625 m in $-2\le x/D\le8$, $\lvert y/D\rvert\le2$, stretched by 1.10 outside |
| Time step; end time | 0.02 s at the start, adapted up to 0.05 s; 120 s |

## Physics and numerical model

The inlet fixes the velocity, the outlet holds $p/\rho=0$, the lateral boundaries $20D$ apart are slip walls (5 % blockage) and the cylinder is no-slip. The span faces are `empty`. The flow starts from $(U_\infty,0.05U_\infty,0)$: the small cross-flow component breaks the symmetry and starts the shedding. Time stepping is first-order implicit Euler.

The force coefficients use the frontal area $Db$, with $b$ the depth of the single cell. The Strouhal number $St=fD/U_\infty$ is the mean frequency of the upward zero crossings of the lift over the last third of the run.

## Reference data

| File | Content | Source | How it was read |
| --- | --- | --- | --- |
| `assets/references/square_cylinder_re100.csv` | Strouhal number and mean drag coefficient at $Re=100$ | Okajima (1982), *J. Fluid Mech.* 123, 379–398 (experiment, $St\approx0.14$); Sohankar, Norberg and Davidson (1998), *Int. J. Numer. Meth. Fluids* 26 ($St=0.146$, $C_D=1.48$); Sen, Mittal and Biswas (2011), *Int. J. Numer. Meth. Fluids* 67, 1160–1174 ($St=0.145$, $C_D=1.53$) | values carried over from earlier versions of this case, not read again from the papers |

`./allplot.sh` shades the range of these values and prints whether the run falls inside it.

## Run

Run commands from this directory. The case runs on one CPU core in about half an hour.

```bash
./allrun.sh
./allplot.sh
```

`./allrun.sh` stops if `solution/` already holds a run; delete it with `./allclean.sh --all`. `./allcontinue.sh` resumes from the latest backup.

## Results

![Drag and lift against time](figures/square_cylinder_forces.png)

![Vorticity of the last frame](figures/square_cylinder_vorticity.png)

![Streamwise velocity on the wake centreline](figures/square_cylinder_wake.png)

The lift oscillation grows from $t\approx30$ s and reaches a constant amplitude, $C_L=\pm0.29$, at about 100 s. Over the last third of the run the mean drag coefficient is 1.540, 0.7 % above the published range, and $St=0.141$, inside it. The reversed flow behind the cylinder reaches $x/D=2.8$ in the last frame.

Discard the start of the run when you average. Reduce the cell size and the time-step limits together to check convergence, and move the lateral walls farther out to see the effect of the blockage.
