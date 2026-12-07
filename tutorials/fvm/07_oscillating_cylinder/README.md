# Oscillating cylinder

A circular cylinder heaves across a uniform stream at $Re_D=100$, at the frequency at which the fixed cylinder sheds vortices. The whole body-fitted mesh moves with the cylinder, and the flow is solved in arbitrary Lagrangian–Eulerian form. The wake locks onto the motion. See [moving meshes](../../../docs/fvm.md#moving-meshes), [boundary conditions](../../../docs/fvm.md#boundary-conditions) and [physical model and units](../../../docs/fvm.md#physical-model-and-units).

| Quantity | Value |
| --- | --- |
| Diameter; freestream | $D=1$ m; $U_\infty=1$ m/s |
| Density; viscosity | 1 kg/m³; 0.01 m²/s, $Re_D=100$ |
| Motion | $y(t)=A\sin(2\pi ft)$, $A=0.2D$, $f=St_0U_\infty/D$ with $St_0=0.165$ (`FREQUENCY_RATIO = 1`) |
| Mesh | O-grid, 128 cells around and 96 radially, first cell $0.005D$, far-field circle of diameter $50D$; one cell across the span |
| Time step; end time | 0.01 s; 120 s, about 20 forcing periods |

## Physics and numerical model

`fvm.HeavingMotion` inside `fvm.MeshMotion` moves the whole grid, far field included, with the cylinder. On a moving mesh the `cylinder` wall is a no-slip wall that moves with the mesh. The upstream half of the far-field circle prescribes the stream; the downstream half holds $p/\rho=0$ and lets the stream enter where the flow reverses. These boundary values are in the inertial frame: far from the cylinder the stream is the same whether or not the boundary moves through it. The fields in `solution/` are also in the inertial frame, on the moved mesh.

The wall cells are thin ($\nu\Delta t/\Delta r^2=4$), so each step takes three PIMPLE outer correctors. $St_0=0.165$ is the shedding frequency of the fixed cylinder at $Re_D=100$ that this case assumes; change `NATURAL_STROUHAL_NUMBER` if your fixed-cylinder run gives another value.

## Run

Run commands from this directory. The case runs on one CPU core in about an hour.

```bash
./allrun.sh
./allplot.sh
```

`./allrun.sh` stops if `solution/` already holds a run; delete it with `./allclean.sh --all`. `./allcontinue.sh` resumes from the latest backup.

## Results

![Drag, lift and lift spectrum](figures/oscillating_cylinder_forces.png)

![Vorticity of the last frame](figures/oscillating_cylinder_vorticity.png)

`samples/forces_history.csv` holds the forces every second step. The coefficients use the frontal area $D\times$ `DEPTH`, and they include the force needed to accelerate the fluid that moves with the cylinder. `./allplot.sh` prints the mean drag, the r.m.s. lift and the lift frequency over the second half of the run: the lift oscillates at the forcing frequency (ratio 1.000) with a fixed phase to the motion, and the drag at twice that frequency, with mean $C_D=1.54$ and r.m.s. $C_L=0.28$.

Change `FREQUENCY_RATIO` to move the forcing away from the natural frequency and find where the wake stops following the cylinder. Refine the grid and the time step together before you quote the coefficients.
