# Taylor–Green vortex decay

## Problem

A periodic array of counter-rotating vortices decays by viscosity alone. The exact solution is known at every time, so this case measures the error of the FVM discretisation directly. It is the first case to run after installing OpenONDA.

## Parameters

| Quantity | Value |
| --- | --- |
| Domain | $[0,2\pi]^2$ m, one cell of $2\pi/24$ m across the span |
| Cells | $24\times24$ (`NUMBER_OF_CELLS`) |
| Density; kinematic viscosity | 1 kg/m³; 0.1 m²/s |
| Amplitude; wave number | $U_0=1$ m/s; $k=1$ m⁻¹ |
| Time step; end time | 0.005 s; 0.05 s, ten steps |

## Geometry and mesh

`setup.py` builds a uniform structured box mesh of the square with `box_mesh_3d`, one cell thick in $z$. There is no body and no surface file.

## Boundary and initial conditions

The $x$ and $y$ faces are paired [cyclic boundaries](../../../docs/user_guide/fvm_cases.md#boundary-conditions) and the two span faces are `empty`. The exact velocity

$$
u=U_0e^{-2\nu k^2t}\sin(kx)\cos(ky),
\qquad
v=-U_0e^{-2\nu k^2t}\cos(kx)\sin(ky),
\qquad w=0,
$$

is set at $t=0$. The kinetic energy and the enstrophy both decay as $e^{-4\nu k^2t}$.

## Models and numerics

The PIMPLE solver advances the laminar flow with central convection (`CONVECTION_SCHEME`) and the default second-order `backward` time scheme ([time and discretisation](../../../docs/theory/fvm.md#time-and-discretisation)). The time step is capped by the Courant number and never exceeds `TIME_STEP_SIZE`. The linear systems are solved directly (`spsolve`).

## Run

From this directory, on one CPU core, in a few seconds:

```bash
./allrun.sh
paraview --state=postprocessing/paraview_state.py
```

`./allrun.sh` stops if `solution/` already holds a run; delete it with `./allclean.sh --all`. `./allcontinue.sh` resumes from the latest backup.

## Results

`postprocessing/decay_errors.py` writes `solution/history.csv` at every step: the computed and exact kinetic energy and enstrophy, their relative errors, the $L_2$ velocity error, the largest continuity error and the largest Courant number. The ParaView state shows the vorticity field beside the kinetic energy and its exact decay. After ten steps the relative error of the kinetic energy is about $1\times10^{-4}$.

To see the order of accuracy, double `NUMBER_OF_CELLS` and halve `TIME_STEP_SIZE` together. `tests/verification/test_taylor_green.py` does this and checks second order in space and time.

## Limits

- The flow is two-dimensional and laminar; the case tests the discretisation, not a turbulence model.
- `CONVECTION_SCHEME = "upwind"` shows the extra numerical dissipation of a first-order scheme, an error that grows with the cell size.

## References

- Taylor and Green (1937), the exact decaying vortex solution used here.
