# Tethered mesosaur swimming with an anguilliform wave

A slender swimming reptile, a Mesosaurus-like body with a long head, webbed hands and feet and a deep tail, is held in a uniform stream at $\mathrm{Re}=1000$ while its midline undulates with an anguilliform travelling wave. The FVM mesh deforms with the body inside a rigid box, and vortex particles carry the wake of the tail. At the Strouhal number of self-propulsion the thrust of the undulation balances the drag, and the mean streamwise force vanishes.

| Quantity | Value |
| --- | --- |
| Body length; freestream | $L=1$ m; 1 m/s in $+x$, snout at $x=-0.5$ m |
| Density; viscosity | 1 kg/m³; 0.001 m²/s, $\mathrm{Re}=UL/\nu=1000$ |
| Body | lofted elliptic sections along width and height profiles, largest width 0.088 L and height 0.104 L; four limbs with webbed paddles, the feet 2.7 times the area of the hands |
| Kinematics | $h(\xi,t)=L\,a(\xi)\sin[2\pi(\xi L/\lambda-ft)]$ along $y$, $a=0.0367+0.0323\xi+0.031\xi^2$, $\lambda=L$, tail amplitude 0.1 L |
| Strouhal number | $\mathrm{St}=2fA_\mathrm{tail}/U=0.85$, $f=4.25$ Hz, interpolated between the self-propelled values at $\mathrm{Re}=300$ and 4000 |
| FVM domain | $[-0.81,0.81]\times[-0.5,0.5]\times[-0.42,0.42]$ m, deformation fading to zero over 0.3 m from the wall |
| Cell and particle spacing | $L/48$ at the interface, $L/96$ around the body and its near wake, $L/384$ within 0.02 m of the wall; about 1.0 million cells |
| FVM step; coupling interval | 0.00037 s; 0.0015 s, four FVM steps, 160 intervals per tail beat |
| Particle domain | $[-1.5,8.5]\times[-2,2]^2$ m, outflow fringe over the last 2.5 m |
| End time; statistics window | 18 tail beats, 4.2 s, for a wake of 4 L; the last 6 |

## Physics and numerical model

The numerical model is that of the [swimming fish](../07_swimming_fish/README.md): the wall points follow the travelling wave exactly, the mesh points near the body move with it and the deformation fades with a quintic weight so the box and its coupling faces stay rigid. The flow is laminar at this Reynolds number: neither solver uses a turbulence model, and the particles use grid-based diffusion with the solenoidal projection of the diffusion lattice.

The length of the visible wake follows from the Reynolds number. Viscosity damps a wake of wavelength $U/f$ as $\exp[-\nu(2\pi f/U)^2t]$, so by this estimate the vortices fall to a tenth of their strength about 3 body lengths behind the tail; at $\mathrm{Re}=300$ and $\mathrm{St}=1.1$ the distance is 0.6 body lengths.

The body is a smooth loft, written as a closed STL on the first run by `geometry/mesosaur_body.py`. The wave is the amplitude envelope and wavelength of an eel, which swims with the whole body bent into about one wavelength; the limbs are fixed to the body and move with its wave, so the thrust comes from the body and the deep tail.

The lengths of the head, neck, trunk, tail, limbs, hands and feet follow published proportions of the skeleton, and the legs trail as in the fossils. The width and depth of the body, the flesh on the limbs and the angles of the limbs are chosen for this case. The web is 0.008 L thick, thicker than in life, so that three cells of $L/384$ span it. The small cells at the tail and round the limbs move at most 0.66 of their size per step, for which `openonda check-motion` warns, and set the FVM step.

The limbs are thinner than the particle lattice, so a particle next to them can lack a bounded, moment-conserving stencil for the wall step of the grid diffusion. Such a particle keeps its strength without its first moments (`wall_fallback_limit`); the run stops if these particles carry more than 1 % of the total strength in one step.

## Reference data

| File | Content | Source | How it was read |
| --- | --- | --- | --- |
| `reference_data/body_proportions.csv` | Lengths of the parts of the skeleton and what the body uses | Modesto (2010), *J. Vertebr. Paleontol.* 30, 1378–1395; Núñez Demarco et al. (2022), *Acta Palaeontol. Pol.* 67, [doi:10.4202/app.00931.2021](https://doi.org/10.4202/app.00931.2021); *Fossil Studies* 3(1), 1 (2025) | read from the text; lengths of different specimens are combined |
| `reference_data/anguilliform_references.csv` | Amplitude envelope and wavelength of the eel wave; St* and Froude efficiency of self-propelled anguilliform swimmers at $\mathrm{Re}=300$ and 4000, power coefficient at $\mathrm{Re}=300$ | Maertens et al. (2017), [arXiv:1604.01065](https://arxiv.org/abs/1604.01065); Tytell et al. (2010), *Integr. Comp. Biol.* 50, 1140–1154, [doi:10.1093/icb/icq057](https://doi.org/10.1093/icb/icq057); Borazjani and Sotiropoulos (2009), *J. Exp. Biol.* 212, 576–592, [doi:10.1242/jeb.025007](https://doi.org/10.1242/jeb.025007) | read directly, the envelope expanded in powers of $\xi$ |

No simulation of a mesosaur exists, and the anguilliform references have no run at $\mathrm{Re}=1000$, so this case is judged by trends: the mean streamwise force should vanish at a Strouhal number between the reference values, St* = 1.1 to 1.3 at $\mathrm{Re}=300$ and 0.62 at $\mathrm{Re}=4000$, and the power the body puts into the fluid should be of the order of the reference value. `python -m postprocessing.validate` gives the mean streamwise force coefficient $C_x=F_x/(\tfrac12\rho U^2L^2)$, the rms lateral force and the mean power over the last whole tail beats, so the comparison can be followed while the run writes.

## Run

Run commands from this directory.

```bash
./allrun.sh
```

`./allrun.sh` runs from $t=0$ into `solution/` and `samples/`. `python setup.py --strouhal 0.8` runs another Strouhal number into `solution/st_0.8/`. `python setup.py --end-time 0.05 --compute-device cpu --cores 1` runs a short check on the CPU; the particle solver otherwise takes the GPU. A second `python setup.py` resumes the latest accepted coupled backup. The run starts with `openonda check-motion`, which applies the body motion to the mesh and stops the run when the mesh would break; `--skip-motion-check` leaves it out.

## Results

A run writes `samples/forces_history.csv`, the pressure and viscous forces on the body and, in the `power` column, the power the fluid does on the deforming wall; `samples/vpm_transverse_x1.5L.csv`, particle velocity and vorticity on a lateral line behind the tail; and `samples/flow_integrals.csv`, the particle invariants every coupling interval. FVM and particle fields and the deformed wall (`solution/walls/`) are written 40 times per tail beat after the tenth tail beat, with a coupled backup every tail beat.

`python -m postprocessing.render_mesosaur_animation frames` and then `video` draw the deformed body and the wake as frames and a full-HD video, and `pack` keeps only the drawn vorticity discs so that the fields can stay on the machine that ran the case ([visualization guide](../../../docs/user_guide/visualization.md)).

## Limits

- The body is tethered: the solver does not integrate the swimming speed of a free swimmer.
- The limbs do not paddle or steer: they move with the body. The laminar boundary layer holds 4 to 9 cells at half the chord of the limbs, 6 to 13 near their rear edge and 14 behind the skull, fewer than the 18 cells the wall-resolved cases use, and 22 to 26 from the chest to the tail; the loads of the limbs are therefore less certain than the wake.
- The mesher refuses limbs that lie against the flanks, because the gap is narrower than a wall cell. Small changes of the limbs in `geometry/mesosaur_body.py` can also fail; the run then stops while it builds the mesh.
- The kinematics are those of an eel, not measured on a mesosaur, whose trunk was probably stiffer; the comparison with the reference swimmer is of trends.
- The box is the smallest that the coupling allows round the swept body, and the FVM vorticity replaces that of the particles up to the tip of the tail. The mean flow behind the tail is nowhere reversed, so the [placement rule](../../../docs/user_guide/coupling.md#placement-rules) for the downstream face gives no length here. The velocity fluctuation is below $0.01U$ on the side faces, far below the limit of $0.2U$, and $0.3U$ on the downstream face, which the wake crosses.
- The deformation must fade to zero before the coupling faces, and the tail may travel at most about a quarter of the interface spacing per coupling interval.
