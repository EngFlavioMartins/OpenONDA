# Tethered mesosaur swimming with an anguilliform wave

A slender swimming reptile, a Mesosaurus-like body with a small head, a long trunk and a deep tail, is held in a uniform stream at $\mathrm{Re}=300$ while its midline undulates with an anguilliform travelling wave. The FVM mesh deforms with the body inside a rigid box, and vortex particles carry the wake of the tail. At the Strouhal number of self-propulsion the thrust of the undulation balances the drag, and the mean streamwise force vanishes.

| Quantity | Value |
| --- | --- |
| Body length; freestream | $L=1$ m; 1 m/s in $+x$, snout at $x=-0.5$ m |
| Density; viscosity | 1 kg/m³; $1/300$ m²/s, $\mathrm{Re}=UL/\nu=300$ |
| Body | lofted elliptic sections along width and height profiles, largest width 0.1 L and height 0.104 L, swellings at the shoulders and the hips |
| Kinematics | $h(\xi,t)=L\,a(\xi)\sin[2\pi(\xi L/\lambda-ft)]$ along $y$, $a=0.0367+0.0323\xi+0.031\xi^2$, $\lambda=L$, tail amplitude 0.1 L |
| Strouhal number | $\mathrm{St}=2fA_\mathrm{tail}/U=1.1$, $f=5.5$ Hz |
| FVM domain | $[-0.95,1.6]\times[-0.65,0.65]^2$ m, deformation fading to zero between 0.03 m and 0.33 m from the wall |
| Cell and particle spacing | $L/48$ at the interface, $L/96$ around the body and its near wake, $L/192$ at the wall; about 1.06 million cells, 0.44 million of them in the deforming zone |
| FVM step; coupling interval | 0.00041 s; 0.0012 s, three FVM steps, 149 intervals per tail beat |
| Particle domain | $[-1.5,8.5]\times[-2,2]^2$ m, outflow fringe over the last 2.5 m |
| End time; statistics window | 12 tail beats; the last 6 |

## Physics and numerical model

The numerical model is that of the [swimming fish](../07_swimming_fish/README.md): the wall points follow the travelling wave exactly, the mesh points near the body move with it and the deformation fades with a quintic weight so the box and its coupling faces stay rigid. The flow is laminar at this Reynolds number: neither solver uses a turbulence model, and the particles use grid-based diffusion with the solenoidal projection of the diffusion lattice.

The body is a smooth loft, written as a closed STL on the first run by `geometry/mesosaur_body.py`. The wave is the amplitude envelope and wavelength of an eel, which swims with the whole body bent into about one wavelength; the limbs are only swellings of the flanks and do not move on their own, so the thrust comes from the body and the deep tail alone.

## Reference data

| File | Content | Source | How it was read |
| --- | --- | --- | --- |
| `reference_data/anguilliform_references.csv` | Amplitude envelope and wavelength of the eel wave; St*, Froude efficiency and power coefficient of a self-propelled anguilliform swimmer at $\mathrm{Re}=300$ | Maertens et al. (2017), [arXiv:1604.01065](https://arxiv.org/abs/1604.01065); Tytell et al. (2010), *Integr. Comp. Biol.* 50, 1140–1154, [doi:10.1093/icb/icq057](https://doi.org/10.1093/icb/icq057) | read directly, the envelope expanded in powers of $\xi$ |

No simulation of a mesosaur exists, so this case is judged by trends: the mean streamwise force changes sign near the Strouhal number of the reference swimmer, and the power the body puts into the fluid is of the order of the reference value. `python -m postprocessing.validate` gives the mean streamwise force coefficient $C_x=F_x/(\tfrac12\rho U^2L^2)$, the rms lateral force and the mean power over the last whole tail beats, so the comparison can be followed while the run writes.

## Run

Run commands from this directory.

```bash
./allrun.sh
```

`./allrun.sh` runs from $t=0$ into `solution/` and `samples/`. `python setup.py --strouhal 0.8` runs another Strouhal number into `solution/st_0.8/`. `python setup.py --end-time 0.05 --compute-device cpu --cores 1` runs a short check on the CPU; the particle solver otherwise takes the GPU. A second `python setup.py` resumes the latest accepted coupled backup. The run starts with `openonda check-motion`, which applies the body motion to the mesh and stops the run when the mesh would break; `--skip-motion-check` leaves it out.

## Results

A run writes `samples/forces_history.csv`, the pressure and viscous forces on the body and, in the `power` column, the power the fluid does on the deforming wall; `samples/vpm_transverse_x1.5L.csv`, particle velocity and vorticity on a lateral line behind the tail; and `samples/flow_integrals.csv`, the particle invariants every coupling interval. FVM and particle fields and the deformed wall (`solution/walls/`) are written 40 times per tail beat over the last six tail beats, with a coupled backup every tail beat.

`python -m postprocessing.render_mesosaur_animation frames` and then `video` draw the deformed body and the wake as frames and a full-HD video, and `pack` keeps only the drawn vorticity discs so that the fields can stay on the machine that ran the case ([visualization guide](../../../docs/user_guide/visualization.md)).

## Limits

- The body is tethered: the solver does not integrate the swimming speed of a free swimmer.
- The limbs are swellings of the flanks that move with the body, and the body has no fins other than the deep tail: paddles at the flanks leave crevices narrower than the wall cell, which the mesher refuses.
- The kinematics are those of an eel, not measured on a mesosaur; the comparison with the reference swimmer is of trends.
- The deformation must fade to zero before the coupling faces, and the tail may travel at most about a quarter of the interface spacing per coupling interval.
