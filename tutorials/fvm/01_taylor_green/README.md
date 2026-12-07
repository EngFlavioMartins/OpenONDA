# Taylor–Green vortex decay

A periodic array of counter-rotating vortices decays by viscosity alone. The exact solution is known at every time, so this case measures the error of the FVM discretisation directly: the first case to run after installing OpenONDA. See [physical model and units](../../../docs/fvm.md#physical-model-and-units), [cyclic boundaries](../../../docs/fvm.md#boundary-conditions) and [time and discretisation](../../../docs/fvm.md#time-and-discretisation).

| Quantity | Value |
| --- | --- |
| Domain | $[0,2\pi]^2$ m, one cell of $2\pi/24$ m across the span |
| Cells | $24\times24$ (`NUMBER_OF_CELLS`) |
| Density; viscosity | 1 kg/m³; 0.1 m²/s |
| Amplitude; wave number | $U_0=1$ m/s; $k=1$ m⁻¹ |
| Time step; end time | 0.005 s; 0.05 s, ten steps |
| Schemes | central convection, second-order backward time stepping |

## Physics and numerical model

The exact velocity is

$$
u=U_0e^{-2\nu k^2t}\sin(kx)\cos(ky),
\qquad
v=-U_0e^{-2\nu k^2t}\cos(kx)\sin(ky),
\qquad w=0,
$$

so the kinetic energy and the enstrophy both decay as $e^{-4\nu k^2t}$. `setup.py` sets this field at $t=0$ and advances it with the PIMPLE solver. The $x$ and $y$ faces are paired cyclic boundaries and the two span faces are `empty`. The time scheme is the solver default, `backward`; `CONVECTION_SCHEME` selects the convection scheme.

## Run

Run commands from this directory. The case runs on one CPU core in a few seconds.

```bash
./allrun.sh
./allplot.sh
```

`./allrun.sh` stops if `solution/` already holds a run; delete it with `./allclean.sh --all`. `./allcontinue.sh` resumes from the latest backup.

## Results

![Kinetic energy and errors against time](figures/taylor_green_decay.png)

`solution/history.csv` holds, at every step, the computed and exact kinetic energy and enstrophy, their relative errors, the $L_2$ velocity error, the largest continuity error and the largest Courant number. `./allplot.sh` draws them in `figures/taylor_green_decay.png`. After ten steps the relative error of the kinetic energy is about $1\times10^{-4}$.

To see the order of accuracy, double `NUMBER_OF_CELLS` and halve `TIME_STEP_SIZE` together. Set `CONVECTION_SCHEME = "upwind"` to see the extra numerical dissipation of a first-order scheme.
