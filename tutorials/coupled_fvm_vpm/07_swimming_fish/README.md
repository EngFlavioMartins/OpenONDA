# Tethered fish swimming with a carangiform travelling wave

A fish-like body is held in a uniform stream at $\mathrm{Re}=300$ while its midline undulates with the carangiform kinematics of Borazjani and Sotiropoulos (2008), *J. Exp. Biol.* 211, 1541–1558 ([doi:10.1242/jeb.015644](https://doi.org/10.1242/jeb.015644)): a lateral wave that runs from snout to tail with an amplitude that grows quadratically along the body. The FVM mesh deforms with the body inside a rigid box, and vortex particles carry the reverse Kármán wake. At the Strouhal number of self-propulsion St* the thrust of the undulation balances the drag, and the mean streamwise force vanishes.

| Quantity | Value |
| --- | --- |
| Body length; freestream | $L=1$ m; 1 m/s in $+x$, snout at $x=-0.5$ m |
| Density; viscosity | 1 kg/m³; $1/300$ m²/s, $\mathrm{Re}=UL/\nu=300$ |
| Body | elliptic cross-sections under NACA four-digit profiles, largest width 0.12 L (along $y$) and height 0.2 L (along $z$) |
| Kinematics | $h(\xi,t)=L\,a(\xi)\sin[2\pi(\xi L/\lambda-ft)]$ along $y$, $a=0.02-0.08\xi+0.16\xi^2$, $\lambda=0.95L$, tail amplitude 0.1 L |
| Strouhal number | $\mathrm{St}=2fA_\mathrm{tail}/U=1.08$, $f=5.4$ Hz, St* of the reference at $\mathrm{Re}=300$ |
| FVM domain | $[-0.95,1.6]\times[-0.65,0.65]^2$ m, deformation fading to zero between 0.03 m and 0.33 m from the wall |
| Cell and particle spacing | $L/48$ at the interface, $L/96$ around the body and its near wake, $L/192$ at the wall; about 1.07 million cells, 0.46 million of them in the deforming zone |
| FVM step; coupling interval | 0.00041 s; 0.0012 s, three FVM steps, 149 intervals per tail beat |
| Particle domain | $[-1.5,8.5]\times[-2,2]^2$ m, outflow fringe over the last 2.5 m |
| End time; statistics window | 12 tail beats, 2.2 s; the last 6 |

## Physics and numerical model

The wall points follow the travelling wave exactly; the mesh points within 0.03 m of the body move with it, and farther out the deformation fades with a quintic weight over 0.5 m, so the box and its coupling faces stay rigid ([deforming walls](../../../docs/theory/fvm.md#deforming-walls)). The FVM mesh flux is the volume each face sweeps, with the coefficients of the second-order backward scheme, and the wall takes the velocity of the deforming surface. The amplitude grows from zero over the first tail beat to avoid an impulsive start.

The particles see the deformed body as a solid that moves with the wave. The outer boundary data of the FVM carry the flow the moving wall induces in the box: the source and vortex sheets of the wall velocity over the wall triangles ([coupling with deforming walls](../../../docs/theory/coupling.md#deforming-walls)). The flow is laminar at this Reynolds number: neither solver uses a turbulence model, and the particles use grid-based diffusion with the solenoidal projection of the diffusion lattice.

The wall cell of $L/192$ puts 12, 17 and 25 cells across the laminar boundary layer at $x=0.1L$, $0.3L$ and $0.6L$ behind the snout, so the shear forces on the body are resolved. The near wake is refined to $L/96$ over $-0.6<x<1.4$ m, $|y|<0.3$ m, $|z|<0.25$ m, about twenty cells across the tail excursion, so the tail vortices keep their vorticity for several body lengths before the particles take over at $L/48$. The fastest wall point, the tail, sets the time step: its peak lateral speed $2\pi fA_\mathrm{tail}=3.4$ m/s with the stream gives a wall Courant number of 0.35 on the wall cell, the grid points move at most 0.46 of the smallest surrounding cell per step, and the tail travels less than a quarter of the interface spacing per coupling interval. The run starts with `openonda check-motion`, which applies the body motion to the mesh and stops the run when the mesh would break; `--skip-motion-check` leaves it out.

## Reference data

| File | Content | Source | How it was read |
| --- | --- | --- | --- |
| `reference_data/borazjani_sotiropoulos_2008.csv` | Amplitude envelope and wavelength; St* at $\mathrm{Re}=300$, 4000 and inviscid; power of the rigid body and of the undulating body at St*, on $\rho U^3L^2$ | Borazjani and Sotiropoulos (2008), *J. Exp. Biol.* 211, 1541–1558, [doi:10.1242/jeb.015644](https://doi.org/10.1242/jeb.015644): eqn 10, results text, table 2 | read directly |

The reference body is a mackerel reconstructed from a real fish, with its caudal fin, in a $2L\times L\times7L$ domain on a curvilinear grid of 0.008 L near the body. Its geometry is not published as a file, so this case swims an analytic body with the same kinematics and Reynolds number. `python -m postprocessing.validate` gives the mean streamwise force coefficient $C_x=F_x/(\tfrac12\rho U^2L^2)$, the rms lateral force and the mean power the body puts into the fluid over the last whole tail beats, so the comparison can be followed while the run writes.

## Run

Run commands from this directory.

```bash
./allrun.sh
```

`./allrun.sh` runs from $t=0$ into `solution/` and `samples/`. `python setup.py --strouhal 0.8` runs another Strouhal number into `solution/st_0.8/`, so St* of this body follows from a few runs around 1.08. `python setup.py --end-time 0.05 --compute-device cpu --cores 1` runs a short check on the CPU; the particle solver otherwise takes the GPU. A second `python setup.py` resumes the latest accepted coupled backup.

## Results

| File | Content |
| --- | --- |
| `reference_data/borazjani_sotiropoulos_2008.csv` | The published values with their conditions, source and how they were read |

A run writes `samples/forces_history.csv`, the pressure and viscous forces on the body and, in the `power` column, the power the fluid does on the deforming wall, 80 times per tail beat; `samples/vpm_transverse_x1.5L.csv`, particle velocity and vorticity on a lateral line one body length behind the tail; and `samples/flow_integrals.csv`, the particle invariants every coupling interval. FVM and particle fields and the deformed wall (`solution/walls/`) are written 40 times per tail beat over the last six tail beats, with a coupled backup every tail beat.

`python -m postprocessing.render_fish_animation frames` and then `video` draw the deformed body and the wake as frames and a full-HD video, and `pack` keeps only the drawn vorticity discs so that the fields can stay on the machine that ran the case ([visualization guide](../../../docs/user_guide/visualization.md)).

## Limits

- The deformation must fade to zero before the coupling faces: the blending distance and the box leave at least the transfer inset and the blending depth of the coupling between the body and the box faces.
- The tail may travel at most about a quarter of the interface spacing per coupling interval; a faster or larger undulation needs more coupling intervals per tail beat.
- The body is tethered: the solver does not integrate the swimming speed of a free fish.
- The particles carry the wake beyond the box at $L/48$, coarser than the near wake.
- The analytic body has no caudal fin, so its St* and power differ from the mackerel of the reference.
