# Wind turbine: blade loading and a viscous wake

A three-bladed turbine extracts power from axial wind. VLM supplies attached blade circulation and loads; a particle wake supplies induced velocity, molecular diffusion and LES. See [VLM](../../../docs/vpm.md#vlm-surfaces-and-wakes) and [diffusion/LES](../../../docs/vpm.md#diffusion-and-les).

| Quantity | Value |
| --- | --- |
| Rotor radius; hub radius | 6 m; 1 m, three blades |
| Wind speed; density; viscosity | 7 m/s; 1.225 kg/m³; $1.5\times10^{-5}$ m²/s |
| Tip-speed ratio | $\lambda=\Omega R/U=7$, $\Omega=8.167$ rad/s |
| Step; duration | 0.006 s; 10.002 s, 13 revolutions |

## Physics and numerical model

The inputs are at the top of [setup.py](setup.py) and in [blade.json](assets/blade.json). The JSON contains chord/twist geometry and chordwise/spanwise panel counts. Inputs are rotor radius $R=6$ m, hub radius 1 m, wind speed $U=7$ m/s, density $\rho=1.225$ kg/m³ and viscosity $\nu=1.5\times10^{-5}$ m²/s. Tip-speed ratio $\lambda=\Omega R/U=7$ gives $\Omega=8.167$ rad/s; rotation ramps over one nominal revolution. Blade chord Reynolds numbers are approximately 0.47–1.15 million.

The time step is 0.006 s and duration 10.002 s (1667 steps, 13 revolutions). The Gaussian wake uses treecode induction ($\theta=0.3$, third-order multipoles), core spreading, Smagorinsky LES with $C_s=0.20$, and wake-core overlap 2.5. Selective viscosity uses coefficient 0.5; filament splitting checks every five steps when strength doubles. Check the resolution of these numerical models together with the blade panels and time step.

## Run

Run commands from this directory.

```bash
./allrun.sh
./allplot.sh
```

The particles run on a GPU (CUDA, Vulkan or Metal) with `compute_device="auto"`, which never falls back to the CPU; without a GPU the run stops with a message.

`./allrun.sh` stops if `solution/` or `samples/` already holds a run; delete it with `./allclean.sh --all`. `./allcontinue.sh` resumes the saved backups; `python setup.py` also continues automatically. `./allplot.sh` renders the animation `assets/rotor_flow.gif`.

## Results

For disk area $A=\pi R^2$, the coefficients are

$$
C_T=\frac{T}{\tfrac12\rho U^2A},\qquad
C_P=\frac{P}{\tfrac12\rho U^3A},
$$

where positive $P$ is extracted shaft power; the thrust and power histories are in `vlm_forces.csv` and the blade loading in `vlm_spanwise_blade_<n>.csv`. The BEM reference uses the same blade geometry, a thin-plate lift polar and hub/tip losses. The final five nominal revolutions define the mean loading and wake profiles.

Wake planes lie at the disk, 1 diameter and 2 diameters downstream (`wake_<n>D.pvd`). Streamwise lines span $x/D=-1$ to 3 on the axis and at $r/R=0.25$, 0.65 and 1.10 (`streamwise_r000.csv` to `streamwise_r110.csv`). Ideal actuator-disk velocities are $u_d/U=1-a$ at the disk and $u_\infty/U=1-2a$ in the far wake; 1D or 2D need not be far enough for that limit. Finite-distance vortex-cylinder induction is a separate approximate comparison.

Loading CSVs are in `samples/rotor/`, with wake planes and lines every 0.018 s from 5 s. Particle frames and backups every 0.024 s are in `solution/rotor/`; open `vlm.pvd` and `vpm.pvd` in ParaView. `assets/rotor_flow.gif` animates the particle wake from rest with the thrust and power coefficients. Compare successive revolution windows, refine the panels, time step and wake cores, and compare developed loads and induction with the BEM reference.

Short startup intervals do not describe a developed rotor wake; use complete averaging windows when comparing loading and induction.

The blade model omits boundary layers, transition, stall and profile drag. Wake LES does not add these blade-section physics. See the [BEM formulation](https://wisdem.readthedocs.io/en/master/wisdem/ccblade/theory.html) for the reference model.
