# Tethered crevalle jack with fins, swimming with a carangiform travelling wave

A crevalle jack with a trunk, a dorsal, an anal and a forked caudal fin is held in a uniform stream at $\mathrm{Re}=3000$ while its midline undulates with the carangiform kinematics of Khalid et al. (2021), *Phys. Rev. Fluids* 6, 073101 ([doi:10.1103/PhysRevFluids.6.073101](https://doi.org/10.1103/PhysRevFluids.6.073101), [arXiv:2010.04748](https://arxiv.org/abs/2010.04748)): a lateral wave that runs from snout to tail with an amplitude that grows along the body. The FVM mesh deforms with the body inside a rigid box, and vortex particles carry the wake. The force and the power of the trunk and of each fin are recorded separately and compared with the published ones.

| Quantity | Value |
| --- | --- |
| Body length; freestream | $L=1$ m; 1 m/s in $+x$, snout at $x=-0.5$ m |
| Density; viscosity | 1 kg/m³; $1/3000$ m²/s, $\mathrm{Re}=UL/\nu=3000$ |
| Trunk | elliptic cross-sections, largest width 0.143 L (along $y$) and height 0.295 L (along $z$) |
| Fins | one plate of thickness 0.008 L in the plane $y=0$; areas 0.008 L² (dorsal), 0.008 L² (anal), 0.023 L² (caudal, with the end of the peduncle) |
| Kinematics | $h(\xi,t)=L\,a(\xi)\sin[2\pi(\xi L/\lambda-ft)]$ along $y$, $a=0.02-0.0825\xi+0.1625\xi^2$, $\lambda=1.05L$, tail amplitude 0.1 L |
| Strouhal number | $\mathrm{St}=2fA_\mathrm{tail}/U=0.33$, $f=1.65$ Hz |
| FVM domain | $[-0.78,0.78]\times[-0.34,0.34]\times[-0.44,0.45]$ m, deformation fading to zero over 0.27 m from the wall |
| Cell and particle spacing | $L/96$ at the interface, $L/192$ round the tail and in the near wake, $L/384$ within 0.03 m of the wall; about 2.8 million cells |
| FVM step; coupling interval | 0.0012 s; 0.0024 s, two FVM steps, 250 intervals per tail beat |
| Particle domain | $[-1.5,15]\times[-1.75,1.75]^2$ m, outflow fringe over the last 2 m |
| End time; statistics window | 22 tail beats, 13.3 s, for a wake of 12 L, 40 body heights; the last 6 |

## Physics and numerical model

The wall points follow the travelling wave exactly; the mesh points near the body move with it, and farther out the deformation fades with a quintic weight over 0.27 m, so the box and its coupling faces stay rigid ([deforming walls](../../../docs/theory/fvm.md#deforming-walls)). The FVM mesh flux is the volume each face sweeps, with the coefficients of the second-order backward scheme, and the wall takes the velocity of the deforming surface. The amplitude grows from zero over the first tail beat to avoid an impulsive start.

The particles see the deformed body as a solid that moves with the wave. The outer boundary data of the FVM carry the flow the moving wall induces in the box: the source and vortex sheets of the wall velocity over the wall triangles ([coupling with deforming walls](../../../docs/theory/coupling.md#deforming-walls)). The flow is laminar at this Reynolds number: neither solver uses a turbulence model, and the particles use grid-based diffusion with the solenoidal projection of the diffusion lattice. A particle at the rim of a fin can lack a full wall stencil; `WALL_FALLBACK_LIMIT` bounds the strength of such particles.

The body surface is contoured by `geometry/fish_body.py` and written as a closed STL on the first run. Later runs keep that file, because the stored mesh belongs to it: delete both after a change of the shape.

The cells of $L/384$ put 11, 17 and 18 cells across the laminar boundary layer at $0.1L$, $0.3L$ and $0.6L$ behind the snout, 6 to 8 across the layer on the caudal fin, and three across the thickness of a fin. The reference has 385 x 129 x 161 points, about 8 million, in its whole flow domain; its text does not give the spacing near the fish or the size of the domain. The tail moves 0.48 of a wall cell per FVM step, and a quarter of the interface spacing, less than half a fin thickness, per coupling interval. The wake decays slowly at this Reynolds number: a disturbance of the wavelength $U/f=0.61L$ falls to a tenth after about 60 L, so the wake is as long as the run. The run starts with `openonda check-motion`, which applies the body motion to the mesh and stops the run when the mesh would break; `--skip-motion-check` leaves it out.

## Reference data

| File | Content | Source | How it was read |
| --- | --- | --- | --- |
| `reference_data/khalid_et_al_2021.csv` | Amplitude envelope and wavelength; mean drag and power coefficients of the trunk and of each fin | Khalid et al. (2021), *Phys. Rev. Fluids* 6, 073101, [doi:10.1103/PhysRevFluids.6.073101](https://doi.org/10.1103/PhysRevFluids.6.073101): kinematics section, table 1, figures 3 and 4 | values of the measured kinematics read directly from table 1, times the ratios at $\lambda=1.05L$ read from the figures (about 1 % of the ratio) |
| `geometry/fish_body.py`, `reference_data/median_fins.csv` | Side and top outline of the trunk, outline of the fins | the same paper, figure 1 | traced; the reading uncertainty is about 0.003 L in the side view and 0.005 L in the width |

The coefficients divide by $\tfrac12\rho U^2A$ and $\tfrac12\rho U^3A$ with the area $A=0.023L^2$ of the caudal fin. `python -m postprocessing.validate` prints the mean drag and power coefficients of every part over the last whole tail beats beside the published ones, also while the run writes.

## Run

Run commands from this directory.

```bash
./allrun.sh
```

`./allrun.sh` runs from $t=0$ into `solution/` and `samples/`. `python setup.py --strouhal 0.4` runs another Strouhal number into `solution/st_0.4/`. `python setup.py --end-time 0.005 --compute-device cpu --cores 1` runs a short check on the CPU; the particle solver otherwise takes the GPU. A second `python setup.py` resumes the latest accepted coupled backup.

## Results

A run writes `samples/forces_history.csv`, the pressure and viscous forces on the whole fish and, in the `power` column, the power the fluid does on the deforming wall, about 80 times per tail beat; `samples/forces_of_parts.csv`, the same for the trunk and each fin (`fish/trunk`, `fish/dorsal_fin`, `fish/anal_fin`, `fish/caudal_fin` in the column `patch`); `samples/vpm_transverse_x1.5L.csv`, particle velocity and vorticity on a lateral line one body length behind the tail; and `samples/flow_integrals.csv`, the particle invariants every coupling interval. FVM and particle fields and the deformed wall (`solution/walls/`) are written about 40 times per tail beat after the tenth tail beat, with a coupled backup every tail beat.

`python -m postprocessing.render_fish_animation frames` and then `video` draw the deformed body and the wake as frames and a full-HD video, and `pack` keeps only the drawn vorticity discs so that the fields can stay on the machine that ran the case ([visualization guide](../../../docs/user_guide/visualization.md)).

## Limits

- The laminar boundary layer holds 11 cells at $0.1L$ behind the snout and 6 to 8 on the caudal fin, against 18 in the wall-resolved cases; the friction on the head and the loads on the fins are those of that resolution.
- Beside the fastest part of the tail the mesh points move up to 0.77 of a cell per FVM step. `openonda check-motion` therefore warns; its limit is 1.
- The deformation must fade to zero before the coupling faces, which sets all six faces of the box; the smallest cells then keep 0.31 of their volume. The box also leaves the transfer inset and the blending depth of the coupling between the swept body and its faces.
- The mean flow behind the tail is nowhere reversed, so the [placement rule](../../../docs/user_guide/coupling.md#placement-rules) for the downstream face gives no length here. The velocity fluctuation is $0.02U$ on the side faces, far below the limit of $0.2U$, and $0.2U$ on the downstream face, which the wake crosses.
- The tail may travel at most about a quarter of the interface spacing per coupling interval; a faster or larger undulation needs more coupling intervals per tail beat.
- The body is tethered: the solver does not integrate the swimming speed of a free fish.
- The fins have a thickness of 0.008 L, while the reference uses membranes without thickness. The pectoral and pelvic fins are left out, as in the reference.
- The reference also swims the measured motion of the fish, which is not published as data; the comparison uses its results for the analytic wave.
