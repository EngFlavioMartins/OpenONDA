# Wing that starts to revolve in still fluid

## Problem

A flat plate at an angle of attack of 45° starts from rest and revolves about a vertical axis in still fluid, the motion of an insect wing between two strokes. A leading-edge vortex forms, stays attached and holds the lift. The geometry, motion and Reynolds number are those of Chen, Wu and Cheng (2020), who report the lift from simulations and from a robotic wing in oil. The FVM box turns with the wing; the particles carry the starting vortex, the tip vortex and the wake in the inertial frame. Both solvers are large-eddy simulations.

## Parameters

| Quantity | Value | Option |
| --- | --- | --- |
| Chord $c$; span $b$; thickness | 1 m; 3 m; 0.03 m | |
| Root cut-off; radius of gyration $R_g$ | 0.9 m; 2.551 m | |
| Angle of attack | 45° | |
| Speed $U=\Omega_0R_g$; Reynolds number $Uc/\nu$ | 1 m/s; 1500 | |
| Travel $\lambda_a$ at $R_g$ with constant angular acceleration | $1c$ | `--acceleration-distance` |
| Fade-out of the acceleration about the end of the ramp | ±0.1 s, about ±$0.1c$ of travel | `--abrupt-ramp` ends it in one step |
| FVM steps of 0.0025 s in one coupling interval | 5 | `--fvm-substeps` |
| Travel at the end | $6c$ at $R_g$, 135° of revolution, at 7 s | `--end-time` |

## Geometry and mesh

`geometry/wing_surface.py` writes the plate: its span along $x$, its leading edge on the radial line through the axis, as in figure 1 of the paper. The octree mesh has cells of 0.06 m at the coupling faces, 0.03 m over the leading-edge and tip vortices, and 0.0075 m on the wing, 1,167,481 cells in all: four cells across its thickness and about eight across a boundary layer of $5c/\sqrt{Re}=0.13c$ (the wall shell grades 2:1: three cells of 0.0075 m, three of 0.015 m, then 0.03 m). The box spans $[-0.42,5.22]\times[-2.58,1.26]\times[-1.98,1.56]$ m about the wing at rest. The particle spacing is 0.06 m and the particle domain $[-6.6,6.6]^2\times[-4.2,3]$ m holds the box at every angle.

## Boundary and initial conditions

The wing is a no-slip wall that turns with the mesh, and the fluid starts at rest. On the outer FVM faces the particles supply the normal velocity and the normal gradient of tangential velocity ([mixed boundary condition](../../../docs/theory/coupling.md#boundary-conditions)).

## Models and numerics

The FVM uses PIMPLE with three outer correctors, the WALE model and a step of 0.0025 s; the coupling interval is 0.0125 s, five FVM steps. In one interval the tip moves 0.0135 m normal to the plate, less than half its thickness, so a particle that the plate overtakes stays on its side of it. The coupler iterates each interval until the residual of the boundary data falls below $3\times10^{-5}$, at most 6 times. The particles use the spectral eddy viscosity of the Kraichnan cusp ([LES](../../../docs/theory/vpm.md)) and a divergence-free projection before each regeneration. The angular speed grows linearly from rest over $T=2\lambda_ac/U$ (`LinearSpinUp` in `setup.py`). The angular acceleration is constant until $T-0.1$ s and falls linearly to zero at $T+0.1$ s, which leaves the final speed as it is and shortens the travel by $10^{-3}c$.

## Run

From this directory:

```bash
./allrun.sh                                     # acceleration over one chord, 24 FVM ranks
python setup.py --abrupt-ramp --fvm-substeps 8  # the published comparison of the lift
./allrun.sh --field-interval 0.0125             # twice the frames
python setup.py --acceleration-distance 0.5     # a steeper start
python -m postprocessing.validate
```

A run writes to `solution/acceleration_1c_rounded/` and `samples/acceleration_1c_rounded/`, with `--abrupt-ramp` to the folders without the suffix; `--fvm-substeps N` adds `_substeps_N`. `validate` takes the same options. The fields are saved every two coupling intervals, 280 frames of about 0.13 GB. `./allcontinue.sh` resumes the latest coupled backup.

## Results

`python -m postprocessing.validate` compares the lift coefficient $C_L=2F_z/(\rho U^2bc)$ against the travel at $R_g$ with the finest mesh of Chen et al. (figure 2) and, at constant speed, with the 3σ band of their experiment (figure 7c). [`reference_data/`](reference_data/README.md) describes the readings.

The published comparison of the lift is a run that ends the acceleration in one step, as Chen et al. state it, with a coupling interval of 0.02 s and a residual of $10^{-5}$. In that run 9.5 % of the particles that the plate overtook came out on its opposite face, because the tip moves more than half the thickness in one interval; the lift does not show it. The solver now returns each particle to the face it came from. The default run gives the published pictures and checks the lift at constant speed.

`python -m postprocessing.render_wing_animation frames` and then `video` draw the wing and its vortices as frames and a full-HD video at 45 frames per second, and `pack` keeps only the drawn vorticity discs, so that the frames can be drawn again without the fields.

## Limits

- The paper states a constant acceleration followed by a constant speed and gives no fade-out, but its lift loses the added-mass part gradually between 0.9 and 1.1 chords of travel. The fade-out here is fitted to that part of the curve, so the lift peak near one chord is not an independent comparison; the lift before 0.9 and after 1.1 chords is.
- The experiment ran in a tank 20 chords wide; the particles describe an unbounded fluid.

## References

- Chen, Wu and Cheng (2020). Leading-edge vortex formation and transient lift generation on a revolving wing at low Reynolds number. Aerosp. Sci. Technol. 97, 105589. [doi:10.1016/j.ast.2019.105589](https://doi.org/10.1016/j.ast.2019.105589).
