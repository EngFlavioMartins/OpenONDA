# Bat-like flyer with flapping, folding and twisting wings

A bat-like body, a torso and a head with a pair of broad swept wings, is held in a uniform stream at $\mathrm{Re}=1000$ on the root chord while the wings flap about the shoulders, draw the tips inwards on the upstroke and twist against the plunge velocity. The FVM mesh deforms with the wings inside a rigid box, and vortex particles carry the wake of the wings and the tip vortices downstream. The wing planform, the Reynolds number, the Strouhal number and the tip excursion follow the bat-inspired wing of Kumar, Seo and Mittal (2025), [arXiv:2501.02034](https://arxiv.org/abs/2501.02034), whose lift and drag are the reference.

| Quantity | Value |
| --- | --- |
| Root chord; freestream | $c=1$ m; 1 m/s in $+x$, from the head to the tail |
| Density; viscosity | 1 kg/m³; $10^{-3}$ m²/s, $\mathrm{Re}=Uc/\nu=1000$ |
| Body | torso and head as ellipsoids, one wing slab across the shoulders; semi-span 2.24 c from the symmetry plane, root chord 1 c, tip chord 0.05 c, free wing area 2.66 c² |
| Kinematics | flap $16^\circ$ about the shoulder hinge at $|y|=0.12$ c; tip drawn inwards by up to $0.2$ of the span on the upstroke; tip twist $15^\circ$ following the plunge velocity |
| Strouhal number | $\mathrm{St}=fH/U=0.25$ with the peak-to-peak tip excursion $H=1.04$ c, $f=0.24$ Hz, period 4.16 s |
| FVM domain | $[-2.7,3.3]\times[-4.5,4.5]\times[-2.4,2.4]$ m, deformation fading to zero between 0.05 m and 1.65 m from the wall |
| Cell and particle spacing | $c/16$ at the interface, $c/32$ around the wings, $c/128$ at the wall; about 2.1 million cells, 1.3 million of them in the deforming zone |
| FVM step; coupling interval | 0.0021 s; 0.0165 s, eight FVM steps, 252 intervals per wing beat |
| Particle domain | $[-3.5,32]\times[-6,6]\times[-4,4]$ m, outflow fringe over the last 4 m |
| End time; statistics window | 6 wing beats, 25 s; the last 4 |

## Physics and numerical model

The mesh points near the body move with the wall and farther out the deformation fades with a quintic weight, so the box and its coupling faces stay rigid ([deforming walls](../../../docs/theory/fvm.md#deforming-walls)). The wing motion is `fvm.FlappingWingDeformation`: a twist about a spanwise pitch axis, then a fold towards the shoulder, then a flap about the shoulder hinge, with the body between the hinges at rest. The motion grows from zero over the first wing beat.

A wing that flaps through $\pm16^\circ$ moves its tip by about 0.5 c, and the fading weight must be wide enough that the mesh does not fold under it. The blending distance of 1.6 c is the narrowest that keeps the smallest cell volume above 30 % of its initial value in `openonda check-motion`; 1.2 c keeps 13 % and 1.0 c inverts cells below the wing. The box follows from it: wing reach, blending depth and the coupling inset of eight and three quarter interface spacings.

The particles see the deformed wings as a solid, and the outer boundary data of the FVM carry the flow of the moving wall ([coupling with deforming walls](../../../docs/theory/coupling.md#deforming-walls)). The flow is laminar at this Reynolds number: neither solver uses a turbulence model, and the particles use grid-based diffusion with the solenoidal projection of the diffusion lattice. The wall Courant number of 0.5 on the fastest wall point sets the FVM step, and the fastest wall point, the wing tip, travels about a quarter of the interface spacing per coupling interval.

The body surface is the zero level set of a signed field, contoured by `geometry/bat_body.py` and written as a closed STL on the first run.

## Reference data

| File | Content | Source | How it was read |
| --- | --- | --- | --- |
| `reference_data/kumar_seo_mittal_2025.csv` | Wing size, tip excursion, Strouhal and Reynolds number; mean lift and drag, and their downstroke and upstroke values, on $\tfrac12\rho U^2A$ | Kumar, Seo and Mittal (2025), [arXiv:2501.02034](https://arxiv.org/abs/2501.02034) | read directly |

The reference wing follows the measured wing-beat kinematics of *Pteropus pumilus* (Riskin et al. 2008), which are not published as a file, and its membrane deforms with the flow. This case is therefore a bat-like flyer with prescribed flapping, folding and twisting wings of the same planform scale, Reynolds number, Strouhal number and tip excursion, and the comparison is of the force levels and of their downstroke and upstroke split, not a point-by-point match. The forces are those on the whole flyer, torso and head included, on the planform area of both free wings. `python -m postprocessing.validate` gives the mean lift and drag coefficients of the cycle, the downstroke and the upstroke over the last whole wing beats, so the comparison can be followed while the run writes; `--plot` also draws both coefficients over the wing beats against the published stroke means in `media/bat_forces.png`.

## Run

Run commands from this directory.

```bash
./allrun.sh
```

`./allrun.sh` runs from $t=0$ into `solution/` and `samples/`. `python setup.py --end-time 0.5 --compute-device cpu --cores 1` runs a short check on the CPU; the particle solver otherwise takes the GPU. A second `python setup.py` resumes the latest accepted coupled backup. The run starts with `openonda check-motion`, which applies the wing motion to the mesh over a wing beat and stops the run when the mesh would break; `--skip-motion-check` leaves it out, and `openonda check-motion .` runs it alone. `--convection-scheme` selects the momentum convection scheme: `linear_upwind` by default, `lust` for a blend of 75 % central and 25 % linear upwind that damps a convected wave a quarter as much ([damping](../../../docs/theory/fvm.md)).

## Results

A run writes `samples/forces_history.csv`, the pressure and viscous forces on the flyer and, in the `power` column, the power the fluid does on the moving wall, 96 times per wing beat; `samples/vpm_transverse_x3c.csv`, particle velocity and vorticity on a lateral line three chords behind the root chord; and `samples/flow_integrals.csv`, the particle invariants every coupling interval. FVM and particle fields and the deformed wall (`solution/walls/`) are written 48 times per wing beat over the last four wing beats, with a coupled backup every wing beat.

`python -m postprocessing.render_bat_animation frames` and then `video` draw the deformed body and the wake as frames and a full-HD video, and `pack` keeps only the drawn vorticity discs so that the fields can stay on the machine that ran the case ([visualization guide](../../../docs/user_guide/visualization.md)).

## Limits

- The wings are rigid membranes with a prescribed motion: there is no fluid-structure coupling, so the membrane does not billow.
- The body is held in the stream: the solver does not integrate the flight of the flyer.
- At the wall cell of $c/128$ the wall shell holds 6 to 10 cells across the laminar boundary layer at the root and 4 to 6 on the outer wing, fewer than the 18 cells the wall-resolved cases use; the forces are those of that resolution.
- The deformation must fade to zero before the coupling faces, which makes the box large; a larger flap or fold needs a wider blending distance and a larger box.
- The particles carry the wake beyond the box at $c/16$, coarser than the near wake.
