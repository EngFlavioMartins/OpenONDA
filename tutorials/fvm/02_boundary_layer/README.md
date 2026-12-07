# Laminar flat-plate boundary layer

A uniform stream meets a flat plate at zero incidence, and a laminar boundary layer grows from the leading edge. The velocity profiles and the skin friction are compared with the Blasius solution. The case shows how to build a stretched wall grid and how to combine inlet, outlet, slip and wall boundaries. See [physical model and units](../../../docs/fvm.md#physical-model-and-units), [mesh setup](../../../docs/fvm.md#mesh-setup) and [boundary conditions](../../../docs/fvm.md#boundary-conditions).

| Quantity | Value |
| --- | --- |
| Plate length; freestream | $L=1$ m; $U_\infty=1$ m/s |
| Density; viscosity | 1 kg/m³; $10^{-4}$ m²/s, $Re_L=10^4$ |
| Domain | $-0.25\le x\le1$ m, $0\le y\le1$ m, one cell across the span |
| Cells | 10 upstream of the plate, 72 along it; first cell 0.0015 m high, growing by 1.12 |
| Time step; end time | 0.005 s at the start, adapted up to 0.02 s; 8 s |

## Physics and numerical model

The lower boundary is a slip wall over $-0.25\le x<0$ and a no-slip plate from $x=0$, so the layer starts at the leading edge. The top is a slip wall, the outlet holds $p/\rho=0$ and the span faces are `empty`. The flow starts from $(U_\infty,0,0)$ and becomes steady after a few flow-through times.

Blasius gives

$$
\eta=y\sqrt{\frac{U_\infty}{\nu x}},
\qquad \frac{u}{U_\infty}=f'(\eta),
\qquad
C_f=\frac{\tau_w}{\tfrac12\rho U_\infty^2}=\frac{0.664}{\sqrt{Re_x}},
\qquad Re_x=\frac{U_\infty x}{\nu}.
$$

The slip top must be far from the plate. The boundary layer displaces the stream upwards, and a top wall close to the plate accelerates it: with the top at $y=0.35$ m the computed friction was 13 % above Blasius.

## Run

Run commands from this directory. The case runs on one CPU core in under a minute.

```bash
./allrun.sh
./allplot.sh
```

`./allrun.sh` stops if `solution/` already holds a run; delete it with `./allclean.sh --all`. `./allcontinue.sh` resumes from the latest backup.

## Results

![Velocity profiles against Blasius](figures/blasius_profiles.png)

![Skin friction against Blasius](figures/skin_friction.png)

At the end of the run `setup.py` writes `solution/profiles.csv`, the velocity at $x/L=0.25$, 0.5 and 0.75 (`STATIONS`), and `solution/cf.csv`, the friction along the plate. `./allplot.sh` compares them with Blasius and prints the differences. The profiles agree with $f'(\eta)$ to within 0.035 $U_\infty$. Over $0.2<x/L<0.95$ the friction is on average 5.6 % above $0.664/\sqrt{Re_x}$. This difference is not a grid error: doubling the cells along the plate or halving the first cell height changes it by less than one percentage point. Blasius theory is the limit of large $Re_x$, and here $Re_x$ is only a few thousand.
