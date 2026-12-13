# Oscillating cylinder

## Problem

A circular cylinder heaves across a uniform stream at $Re_D=100$, at the frequency at which the fixed cylinder sheds vortices. The whole body-fitted mesh moves with the cylinder, and the flow is solved in arbitrary Lagrangian–Eulerian form. The wake locks onto the motion.

## Parameters

| Quantity | Value |
| --- | --- |
| Diameter; freestream | $D=1$ m; $U_\infty=1$ m/s |
| Density; kinematic viscosity | 1 kg/m³; 0.01 m²/s, $Re_D=100$ |
| Motion | $y(t)=A\sin(2\pi ft)$, $A=0.2D$, $f=St_0U_\infty/D$ with $St_0=0.165$ (`FREQUENCY_RATIO = 1`) |
| Time step; end time | 0.01 s; 120 s, about 20 forcing periods |

## Geometry and mesh

`geometry/mesh_cylinder.py` builds an O-grid with 128 cells around the cylinder and 96 radially, a first cell of $0.005D$ and a far-field circle of diameter $50D$, one cell (`DEPTH`) across the span. `fvm.HeavingMotion` inside `fvm.MeshMotion` moves the whole grid, far field included, with the cylinder ([moving meshes](../../../docs/theory/fvm.md#moving-meshes)).

## Boundary and initial conditions

On a moving mesh the `cylinder` wall is a no-slip wall that moves with the mesh. The upstream half of the far-field circle prescribes the stream; the downstream half holds $p/\rho=0$ and lets the stream enter where the flow reverses ([boundary conditions](../../../docs/user_guide/fvm_cases.md#boundary-conditions)). These boundary values are in the inertial frame: far from the cylinder the stream is the same whether or not the boundary moves through it. The span faces are `empty`. The flow starts from the freestream.

## Models and numerics

The PIMPLE solver advances the laminar flow in arbitrary Lagrangian–Eulerian form. The wall cells are thin ($\nu\Delta t/\Delta r^2=4$), so each step takes three PIMPLE outer correctors. The fields in `solution/` are in the inertial frame, on the moved mesh.

## Run

From this directory, on one CPU core, in about an hour:

```bash
./allrun.sh
python -m postprocessing.statistics
paraview --state=postprocessing/paraview_state.py
```

`./allrun.sh` stops if `solution/` already holds a run; delete it with `./allclean.sh --all`. `./allcontinue.sh` resumes from the latest backup.

## Results

`samples/forces_history.csv` holds the forces every second step. The coefficients use the frontal area $D\times$ `DEPTH`, and they include the force needed to accelerate the fluid that moves with the cylinder. The ParaView state shows the vorticity beside the drag and lift histories. `python -m postprocessing.statistics` prints the mean drag, the r.m.s. lift and the lift frequency over the second half of the run: the lift oscillates at the forcing frequency (ratio 1.000) with a fixed phase to the motion, and the drag at twice that frequency, with mean $C_D=1.54$ and r.m.s. $C_L=0.28$.

Change `FREQUENCY_RATIO` to move the forcing away from the natural frequency and find where the wake stops following the cylinder.

## Limits

- $St_0=0.165$ is the shedding frequency of the fixed cylinder that this case assumes; change `NATURAL_STROUHAL_NUMBER` if your fixed-cylinder run gives another value.
- Refine the grid and the time step together before quoting the coefficients.

## References

- None; the case shows lock-in qualitatively. The three-dimensional coupled version is the [coupled oscillating cylinder](../../coupled_fvm_vpm/04_oscillating_cylinder/README.md).
