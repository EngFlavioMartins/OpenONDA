# Backward-facing step

## Problem

A laminar channel flow passes a sudden 2:1 expansion. The flow separates at the step corner and reattaches downstream, enclosing a recirculation region. The case shows a parabolic inlet profile, no-slip channel walls and an adaptive time step.

## Parameters

| Quantity | Value |
| --- | --- |
| Step height; bulk inlet velocity | $h=1$ m; $U_b=1$ m/s |
| Density; kinematic viscosity | 1 kg/m³; 0.01 m²/s, $Re_h=U_bh/\nu=100$ |
| Domain | inlet channel $h\le y\le2h$ over $-4h\le x<0$; $0\le y\le2h$ over $0\le x\le20h$; one cell across the span |
| Time step; end time | 0.02 s at the start, adapted up to 0.05 s; 80 s |

## Geometry and mesh

`geometry/mesh_step.py` builds a structured grid with 24 cells upstream and 120 downstream of the step, 16 across the outlet height $2h$ and 8 across the inlet channel. `N_HEIGHT` must stay even, so that the inlet channel gets half of the cells across the outlet.

## Boundary and initial conditions

The inlet profile is

$$
u(y)=6U_b\,\eta(1-\eta),
\qquad \eta=\frac{y-h}{h},
\qquad v=w=0.
$$

The walls are no-slip, the outlet holds $p/\rho=0$ and the span faces are `empty` ([boundary conditions](../../../docs/user_guide/fvm_cases.md#boundary-conditions)). The flow starts from the fully developed channel profile on each side of the step.

## Models and numerics

The PIMPLE solver advances the laminar flow with Gauss gradients and a time step adapted to the Courant number, up to 0.05 s ([time and discretisation](../../../docs/theory/fvm.md#time-and-discretisation)). The reattachment point $x_r$ is where the streamwise velocity in the first cell row above the lower wall changes sign from negative to positive (`postprocessing/reattachment.py`).

## Run

From this directory, on one CPU core, in about a minute:

```bash
./allrun.sh
paraview --state=postprocessing/paraview_state.py
```

`./allrun.sh` stops if `solution/` already holds a run; delete it with `./allclean.sh --all`. `./allcontinue.sh` resumes from the latest backup.

## Results

`solution/reattachment_history.csv` holds $x_r/h$, the strongest reverse velocity near the wall, the largest continuity error and the largest Courant number at every step. The recirculation region grows slowly: $x_r/h$ is 3.4 at $t=10$ s, 4.6 at 30 s, 4.83 at 60 s and 4.85 at the end, 80 s.

## Limits

- The grid is coarse: refine it in both directions before taking $x_r$ as converged.
- The reattachment length settles only after about 60 s; a shorter run underestimates it.

## References

- No published data are compared; the case shows the set-up of an internal separated flow.
