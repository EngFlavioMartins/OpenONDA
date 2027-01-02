# Bat with membrane wings that follow a measured wing beat

A bat with an arm, three finger bones and a membrane on each side is held in a uniform stream at $\mathrm{Re}=1000$ on the root chord while its wings beat. The joints of the wings follow the positions that Kumar, Seo and Mittal (2025), [arXiv:2501.02034](https://arxiv.org/abs/2501.02034), show for a little golden-mantled flying fox, *Pteropus pumilus*, and the membrane follows the bones. The FVM mesh deforms with the wings inside a rigid box, and vortex particles carry the wake of the wings and the tip vortices downstream. The lift and drag of the reference wing are the comparison.

| Quantity | Value |
| --- | --- |
| Root chord; freestream | $c=1$ m from the shoulder to the ankle; 1 m/s in $+x$, from the head to the tail |
| Density; viscosity | 1 kg/m³; $10^{-3}$ m²/s, $\mathrm{Re}=Uc/\nu=1000$ |
| Body | length 1.59 c, width 0.5 c, with a head, two ears and two legs |
| Wings | membrane of thickness 0.025 c through the arm (elbow, wrist) and the third, fourth and fifth digit, scalloped between the finger tips; tips at 2.0 c from the symmetry plane in the mean pose, membrane area 2.49 c² for both wings |
| Kinematics | positions of ten moving joints at five instants of the beat, joined by two Fourier harmonics; the tip travels 0.96 c up and down and 1.05 c fore and aft |
| Strouhal number | $\mathrm{St}=fH/U=0.25$ with the peak-to-peak vertical tip travel $H=0.956$ c, $f=0.26$ Hz, period 3.82 s |
| FVM domain | $[-2.8,3.2]\times[-4.2,4.2]\times[-2.4,2.75]$ m, deformation fading to zero over 2.15 m from the wall |
| Cell and particle spacing | $c/16$ at the interface, $c/32$ around the wings, $c/128$ within 0.065 m of the wall; about 3.9 million cells |
| FVM step; coupling interval | 0.0016 s; 0.0081 s, five FVM steps, 470 intervals per wing beat |
| Particle domain | $[-3.5,40]\times[-5.5,5.5]\times[-5,4]$ m, outflow fringe over the last 4 m |
| End time; statistics window | 9 wing beats, 34 s, for a wake of 30 chords; the last 4 |

## Physics and numerical model

`reference_data/wing_joints.csv` holds the positions of the joints. A Fourier series with two harmonics passes through the five instants, and a thin-plate spline over the plan view carries the motion of the bones to the membrane between them (`geometry/wing_skeleton.py`). The body is built in the mean pose of the joints, and the motion grows from zero over the first wing beat. The mesh points near the body move with the wall and farther out the deformation fades with a quintic weight, so the box and its coupling faces stay rigid ([deforming walls](../../../docs/theory/fvm.md#deforming-walls)).

The particles see the deformed wings as a solid, and the outer boundary data of the FVM carry the flow of the moving wall ([coupling with deforming walls](../../../docs/theory/coupling.md#deforming-walls)). The flow is laminar at this Reynolds number: neither solver uses a turbulence model, and the particles use grid-based diffusion with the solenoidal projection of the diffusion lattice. The wall Courant number of 0.47 on the fastest wall point with the stream sets the FVM step. The wing tip travels less than half the thickness of the membrane per coupling interval, so that no particle passes through it. A particle in the corner between a wing and the body can lack a full wall stencil; `WALL_FALLBACK_LIMIT` bounds the strength of such particles.

The body surface is the zero level set of a signed field, contoured by `geometry/bat_body.py` and written as a closed STL on the first run.

## Reference data

| File | Content | Source | How it was read |
| --- | --- | --- | --- |
| `reference_data/kumar_seo_mittal_2025.csv` | Wing size, tip excursion, Strouhal and Reynolds number; mean lift and drag, and their downstroke and upstroke values, on $\tfrac12\rho U^2A$ | Kumar, Seo and Mittal (2025), [arXiv:2501.02034](https://arxiv.org/abs/2501.02034) | read directly |
| `reference_data/wing_joints.csv` | Positions of the joints at five instants of the wing beat, on the distance from the shoulder to the ankle | the same paper, figure 1(a) | traced from the three views; the top views printed for $t/T=0.4$ and $0.8$ belong to each other's instant, as the side and front views show |
| `geometry/bat_body.py` | Plan outline of the body and of the membrane | the same paper, figure 1(b) | traced; the height of the body, the bone radii and the ears are chosen |

The traced wing tip travels 0.956 c up and down, as the closed curve drawn in the figure does (0.957 c), with the distance c from the shoulder to the ankle. The text of the paper gives 1.06 root chords. The root edge of the membrane drawn in figure 1(b) is 0.94 c long; on that length the span agrees with the text within 1 %, the tip travel is 4 % smaller and the Reynolds number is 940. The Strouhal number uses the traced travel. The coefficients use the area of the traced membrane in the mean pose, 1 % more than at the start of the beat, because the paper does not give the value of its wing area. Two checks support the traced joints. Every bone keeps its length within 3 % over the five instants, and the paths of the wrist and of the tip through the beat agree within 0.03 c with the closed curves drawn in the figure. The reference simulates one wing beside a symmetry plane, without a body, as a membrane without thickness that bends with the flow. `samples/forces_of_parts.csv` therefore holds the force on the wings alone (`bat/wings`), and the comparison is of the mean levels and of their downstroke and upstroke split. `python -m postprocessing.validate` prints the mean lift and drag coefficients of the wings over the last whole wing beats, also while the run writes; `--plot` draws both coefficients over the wing beats against the published stroke means in `media/bat_forces.png`.

## Run

Run commands from this directory.

```bash
./allrun.sh
```

`./allrun.sh` runs from $t=0$ into `solution/` and `samples/`. `python setup.py --end-time 0.05 --compute-device cpu --cores 1` runs a short check on the CPU; the particle solver otherwise takes the GPU. A second `python setup.py` resumes the latest accepted coupled backup. The run starts with `openonda check-motion`, which applies the wing motion to the mesh over the start-up beat and one full beat and stops the run when the mesh would break; `--skip-motion-check` leaves it out, and `openonda check-motion . --period 7.65 --samples 48` runs it alone. `--convection-scheme` selects the momentum convection scheme: `linear_upwind` by default, `lust` for a blend of 75 % central and 25 % linear upwind that damps a convected wave a quarter as much ([damping](../../../docs/theory/fvm.md)).

## Results

A run writes `samples/forces_history.csv`, the pressure and viscous forces on the bat and, in the `power` column, the power the fluid does on the moving wall, about 96 times per wing beat; `samples/forces_of_parts.csv`, the same with a row for the wings alone; `samples/vpm_transverse_x3c.csv`, particle velocity and vorticity on a lateral line three chords behind the root chord; and `samples/flow_integrals.csv`, the particle invariants every coupling interval. FVM and particle fields and the deformed wall (`solution/walls/`) are written about 48 times per wing beat after the fifth wing beat, with a coupled backup every wing beat.

`python -m postprocessing.render_bat_animation frames` and then `video` draw the deformed body and the wake as frames and a full-HD video, and `pack` keeps only the drawn vorticity discs so that the fields can stay on the machine that ran the case ([visualization guide](../../../docs/user_guide/visualization.md)).

## Limits

- The membrane follows the bones with a prescribed motion: there is no fluid-structure coupling, so it does not billow.
- The body is held in the stream: the solver does not integrate the flight of the bat.
- The wall cells of $c/128$ put 7 to 9 cells across the laminar boundary layer at a quarter of the local chord, 9 to 13 at half and 13 to 17 near the trailing edge, and 8 to 14 on the body, against 18 in the wall-resolved cases; the forces are those of that resolution.
- Beside the fastest part of the wing the mesh points move up to 0.46 of a cell per FVM step, and the smallest cells shrink to 0.31 of their volume. `openonda check-motion` warns at 0.5 and 0.3, so a larger wing beat needs a shorter step and a longer fading distance.
- The deformation must fade to zero before the coupling faces, which makes the box large; a larger motion needs a wider blending distance and a larger box.
- The particles carry the wake beyond the box at $c/16$, coarser than the near wake.
