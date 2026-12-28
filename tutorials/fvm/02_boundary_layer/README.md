# Laminar flat-plate boundary layer

## Problem

A uniform stream meets a flat plate at zero incidence, and a laminar boundary layer grows from the leading edge. The velocity profiles and the skin friction are compared with the Blasius solution. The case shows how to build a stretched wall grid and how to combine inlet, outlet, slip and wall boundaries.

## Parameters

| Quantity | Value |
| --- | --- |
| Plate length; freestream | $L=1$ m; $U_\infty=1$ m/s |
| Density; kinematic viscosity | 1 kg/m³; $10^{-4}$ m²/s, $Re_L=10^4$ |
| Domain | $-0.25\le x\le1$ m, $0\le y\le1$ m, one cell across the span |
| Time step; end time | 0.005 s at the start, adapted up to 0.02 s; 8 s |

## Geometry and mesh

`geometry/mesh_plate.py` builds a structured grid with 10 cells upstream of the plate and 72 along it ([mesh setup](../../../docs/user_guide/fvm_cases.md#mesh-setup)). The first cell above the wall is 0.0015 m high and the cells grow by a factor 1.12 away from it.

## Boundary and initial conditions

The lower boundary is a slip wall over $-0.25\le x<0$ and a no-slip plate from $x=0$, so the layer starts at the leading edge. The inlet imposes $(U_\infty,0,0)$, the top is a slip wall, the outlet holds $p/\rho=0$ and the span faces are `empty` ([boundary conditions](../../../docs/user_guide/fvm_cases.md#boundary-conditions)). The flow starts from $(U_\infty,0,0)$ and becomes steady after a few flow-through times.

## Models and numerics

The PIMPLE solver advances the laminar flow with Gauss gradients and a time step adapted to the Courant number, up to 0.02 s. The comparison uses the Blasius solution

$$
\eta=y\sqrt{\frac{U_\infty}{\nu x}},
\qquad \frac{u}{U_\infty}=f'(\eta),
\qquad
C_f=\frac{\tau_w}{\tfrac12\rho U_\infty^2}=\frac{0.664}{\sqrt{Re_x}},
\qquad Re_x=\frac{U_\infty x}{\nu}.
$$

## Run

From this directory, on one CPU core, in under a minute:

```bash
./allrun.sh
python -m postprocessing.blasius
paraview --state=postprocessing/paraview_state.py
```

`./allrun.sh` stops if `solution/` already holds a run; delete it with `./allclean.sh --all`. `./allcontinue.sh` resumes from the latest backup.

## Results

At the end of the run `setup.py` writes `solution/profiles.csv`, the velocity at $x/L=0.25$, 0.5 and 0.75 (`STATIONS`), and `solution/cf.csv`, the friction along the plate. `python -m postprocessing.blasius` compares them with Blasius and prints the differences. The profiles agree with $f'(\eta)$ to within 0.035 $U_\infty$. Over $0.2<x/L<0.95$ the friction is on average 5.6 % above $0.664/\sqrt{Re_x}$. This difference is not a grid error: doubling the cells along the plate or halving the first cell height changes it by less than one percentage point. Blasius theory is the limit of large $Re_x$, and here $Re_x$ is only a few thousand.

## Limits

- The slip top must be far from the plate. The boundary layer displaces the stream upwards, and a top wall close to the plate accelerates it: with the top at $y=0.35$ m the friction is 13 % above Blasius.
- The Blasius comparison holds only while the layer is laminar and $Re_x$ is large; near the leading edge it does not apply.

## References

- Blasius (1908), the similarity solution of the laminar flat-plate boundary layer.
