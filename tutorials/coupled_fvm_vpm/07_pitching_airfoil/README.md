# Heaving and pitching NACA 0012 airfoil at $Re=1000$

A no-slip NACA 0012 airfoil heaves across a uniform stream and pitches about its quarter chord, the motion of case C090 of Moriche, Flores and García-Villalba (2017), *J. Fluid Mech.* 828, 395–423 ([doi:10.1017/jfm.2017.508](https://doi.org/10.1017/jfm.2017.508), [arXiv:1707.07440](https://arxiv.org/abs/1707.07440)), whose table 1 gives the forces this case is compared with. A span of one chord lies between free-slip planes. The FVM box and mesh heave and turn with the airfoil; vortex particles carry the outer wake. Both solvers are large-eddy simulations.

| Quantity | Value |
| --- | --- |
| Chord; freestream | 1 m; 1 m/s in $+x$ |
| Density; viscosity | 1 kg/m³; $10^{-3}$ m²/s, $\mathrm{Re}=1000$ |
| Motion | $h(t)=h_0\cos(2\pi ft)$, $h_0=c$; $\theta(t)=\theta_m+\theta_0\cos(2\pi ft+\phi)$ about $c/4$, nose up, $\theta_m=20°$, $\theta_0=30°$, $\phi=90°$; $k=2\pi fc/U_\infty=1.41$, period $T=4.456$ s |
| Span | 1 m between free-slip planes |
| FVM domain | $[-1.6,2.0]\times[-1.4,1.4]$ m in the frame of the airfoil, mid-chord at the origin, extruded over the span |
| Cell and particle spacing | 0.04 m at the interface and across the span, 0.02 m at the wall; 99,225 cells |
| Coupling interval; FVM step | $T/300$; 5 FVM steps per interval |
| Particle domain | $[-3,19]\times[-7,5]$ m relative to the pivot, outflow fringe over the last 9 m |
| End time; statistics window | 8 periods, 35.6 s; the last 4 periods, two periods of the flow, which repeats every $2T$ |

## Physics and numerical model

The box heaves $\pm1c$ and turns $\pm30^\circ$, so the wake shed a distance $s$ earlier lies up to $2h_0\sin(\pi s/UT)$ off its axis and sweeps across its sides. At points fixed in the box the wake fluctuation $\sqrt{u_\mathrm{rms}^2+v_\mathrm{rms}^2}$ on the $\pm1.4$ m sides reaches $1.2U_\infty$, six times the $0.2U_\infty$ that the [placement rule](../../../docs/coupling.md#geometry-and-mesh) sets for fixed boxes, and keeping it below that limit needed sides at $y=-3.2$ and $3.6$ m. The swept wake is not a coupling error, though: on the planar version of this case the particle velocity matched the FVM on the $\pm1.4$ m sides to $0.014U_\infty$ over eight periods, and the mean and rms lift came within 0.8% of Moriche et al. The replacement region ends $0.94c$ behind the trailing edge, 2.2 times the distance of the peak of the fluctuation on the wake axis.

The airfoil is drawn at its mean angle $\theta_m$ and the motion pivots about its quarter chord: the heave is a `HeavingMotion` and the oscillating pitch a `PitchingMotion` about $-z$, superposed by `CompositeMotion` about the pivot. The mesh is a two-dimensional octree section of the airfoil, cells of 0.04 m refined to 0.02 m at the wall, extruded across the span in 25 layers. The particles are solved in the frame translating with the pivot; the transfer region, transfer lattice, interpolation stencils and walls are kept in the coordinates of the turning box ([moving bodies](../../../docs/coupling.md#moving-bodies)). Three outer PIMPLE passes converge each step of the accelerating mesh ([FVM moving meshes](../../../docs/fvm.md#moving-meshes)). The coupling interval is short, $T/300$: relative to the particles, which follow the heave, the trailing edge turns about the pivot at up to 0.55 m/s, and the particle walls may move at most a quarter particle spacing per interval.

The FVM uses the equilibrium Smagorinsky model and the particles the spectral eddy viscosity of the Kraichnan cusp on the diffusion lattice ([LES](../../../docs/vpm.md)). Before each regeneration the diffusion lattice is projected onto its divergence-free part (`gbd(solenoidal_projection=True)`): without it the divergence error of the particles grew over the wake transition until stretching stopped the run at $t=10.8$ s. The leading-edge vortices of this motion break down into three-dimensional structures. Moriche et al. (2017) give two-dimensional forces; their three-dimensional runs of the same motion, Moriche et al. (2016), *Int. J. Heat Fluid Flow* 62, 44–55, found lift and thrust close to the two-dimensional values.

## Reference data

| File | Content | Source | How it was read |
| --- | --- | --- | --- |
| `assets/published_values.csv` | Mean and rms (standard deviation) of the thrust coefficient $c_t=-2F_x/(\rho U_\infty^2c)$ and of the lift coefficient $c_l=2F_z/(\rho U_\infty^2c)$, and the propulsive efficiency, of case C090, over $T_\mathrm{av}=2T$ | Moriche, Flores and García-Villalba (2017), *J. Fluid Mech.* 828, 395–423, [doi:10.1017/jfm.2017.508](https://doi.org/10.1017/jfm.2017.508), [arXiv:1707.07440](https://arxiv.org/abs/1707.07440): table 1; definitions in their eqs. 4, 7 and 8 | read directly |

Their simulation is two-dimensional (immersed boundaries, 128 points per chord, a $25c\times15c$ domain with free-slip sides); Moriche et al. (2016), *Int. J. Heat Fluid Flow* 62, 44–55, report three-dimensional runs of the same kind of motion with forces close to the two-dimensional ones. `python -m assets.validate` computes the four statistics over the latest whole double periods of the samples, so the comparison can be followed while the run writes.

## Run

Run commands from this directory.

```bash
./allrun.sh
```

`./allrun.sh` starts from $t=0$; `./allcontinue.sh` resumes the latest accepted coupled backup. `python setup.py --end-time 0.5 --compute-device cpu` runs a short check on the CPU; the particle solver otherwise takes the GPU.

## Results

`./allplot.sh` writes the figures to `figures/`; the statistics come from the analysis of the run in `analysis/S1/`, written by [`part2_analysis/analyse.py`](../part2_analysis/analyse.py).

| File | Content |
| --- | --- |
| `assets/published_values.csv` | The published values with their conditions, source, table, and how they were read |

A run writes `samples/forces_history.csv`, the drag, lift and quarter-chord moment coefficients of the span and the power of the fluid on the airfoil, 100 times per period; `samples/motion_history.csv`, the position, velocity and angular velocity of the pivot, 100 times per period; `samples/vpm_transverse_x2.csv` and `_x4.csv`, particle velocity and vorticity on transverse lines at mid-span, fixed in the inertial frame, 50 per period; and `samples/flow_integrals.csv`, the particle invariants every coupling interval. FVM and particle fields are written 37.5 times per period from the start, every eighth coupling interval, 300 frames, for the contour plots and the animations, with a coupled backup every period. The particles are solved in the frame of the heaving pivot and written in the inertial frame, where the FVM writes its moving mesh. The thrust coefficient of Moriche et al. is $c_t=-C_D$.
