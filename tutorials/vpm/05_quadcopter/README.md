# Quadcopter in climb

## Problem

Four counter-rotating, two-bladed rotors generate interacting wakes in axial climb. The mean thrust of each rotor is compared with isolated-rotor blade-element momentum (BEM) theory.

<p align="center">
  <img src="media/quadcopter_flow.gif" alt="Four rotor wakes, coloured by rotor, during quadcopter climb" width="700">
</p>

## Parameters

| Quantity | Value |
| --- | --- |
| Rotors | four, two blades each, radius 0.15 m, hub radius 0.03 m, centres at $(\pm0.18,\pm0.18,0)$ m |
| Blades | root/tip chord 0.025/0.015 m, pitch 28°/12° |
| Rotor speed; climb speed | 4000 rpm; 5 m/s |
| Density; kinematic viscosity | 1.225 kg/m³; $1.5\times10^{-5}$ m²/s; blade chord Reynolds numbers about 22,000–63,000 |
| Particle spacing | $h=10$ mm, about 15 cells per tip radius |
| Step; duration | $2.083\times10^{-4}$ s, 72 steps per revolution (5°); 0.3 s, 20 revolutions |

## Geometry and mesh

`setup.py` writes the blade surfaces of [geometry/blade.py](geometry/blade.py) to `geometry/blade_cw.json` and `geometry/blade_ccw.json`, each with 4 chordwise and 12 spanwise panels ([VLM surfaces](../../../docs/theory/vpm.md#vlm-surfaces-and-wakes)). The rotor centres leave 6 cm between neighbouring tips, and the rotation directions alternate. The particles live in $x,y\in[-0.6,0.6]$ m and $z\in[-1.6,0.25]$ m; the wake leaves through a 0.4 m outflow fringe on the lower face, about $9R$ below the rotors.

## Boundary and initial conditions

Rotation starts at operating speed, with the leading edges facing the rotational relative wind, in a uniform climb stream with no wake.

## Models and numerics

The wake uses Gaussian particles and transposed fast-multipole (FMM) induction. Viscous diffusion runs on a grid-based (GBD) lattice of spacing $h$, with the spectral-cusp LES on the same lattice and a solenoidal projection that keeps the particle strengths consistent with the vorticity they induce ([diffusion and LES](../../../docs/theory/vpm.md#diffusion-and-les)). For each rotor, with $A=\pi R^2$,

$$
C_T=\frac{T}{\rho A(\Omega R)^2},\qquad
C_P=\frac{P}{\rho A(\Omega R)^3}.
$$

Positive $P$ is shaft input, the negative of fluid-on-blade rotational power.

## Run

From this directory; the particles run on a GPU.

```bash
./allrun.sh
paraview --state=postprocessing/paraview_state.py
```

`./allrun.sh` stops if `solution/` or `samples/` already holds a run; delete it with `./allclean.sh --all`. `./allcontinue.sh` resumes saved backups; `python setup.py --end-time 0.002 --compute-device cpu` runs a short test on the CPU. `python -m postprocessing.render_quadcopter_animation` renders `media/quadcopter_flow.gif`.

## Results

Wake planes and particle frames are written six times per revolution, flow integrals once per revolution and backups every two revolutions. Over revolutions 10–20 the mean thrust coefficient of a rotor is 0.0101, against 0.0102 from BEM, and stays within ±5 % of that mean; the Lagrangian CFL number stays below 0.05 (`samples/quadcopter/vlm_surface_forces.csv`, `flow_integrals.csv`).

Force and loading records and velocity planes at $z=-0.35$ and −0.70 m (`sampled_zplane.pvd`, `sampled_zplane_deep.pvd`) are in `samples/quadcopter/`; the enstrophy history is in `flow_integrals.csv`. Average the wake planes over the final four revolutions, after the starting vortex has passed both planes. The ParaView state shows the blades and the four particle wakes beside the thrust and power histories of each rotor; `media/quadcopter_flow.gif` animates the four wakes, coloured by rotor, with the thrust and power coefficients averaged over the rotors.

## Limits

- The climb speed matters: at 3 m/s the four starting vortices lift vorticity back into the rotor plane between the slipstreams and the blades strike it; at 5 m/s the climb carries it away.
- The VLM does not resolve low-Reynolds-number blade boundary layers or stall.
- The wake must stay inside the retained domain for the impulse check; a complete study still needs panel, time-step and particle-core convergence.

## References

- Isolated-rotor BEM with a thin-plate lift polar and hub and tip losses is the comparison. It omits rotor interference, transition, profile drag and stall; the power excludes motor electrical losses.
