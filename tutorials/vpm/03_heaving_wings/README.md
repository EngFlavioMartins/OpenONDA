# Two flapping wings in tandem: wake recapture

## Problem

Two rectangular wings of aspect ratio 4 fly one behind the other, each heaving and pitching. The hind wing flies through the wake of the fore wing, and the phase between the two decides what it meets there: it either slips between the fore wing's vortices or strikes them. This is the mechanism of Muscutt, Weymouth and Ganapathisubramani (2017) for in-line flapping foils, and the three-dimensional set-up of Lagopoulos, Weymouth and Ganapathisubramani (2023), whose kinematics the case uses.

<p align="center">
  <img src="media/heaving_wings.gif" alt="Wake shed by two heaving and pitching wings in tandem" width="800">
</p>

## Parameters

| Quantity | Value |
| --- | --- |
| Wings | rectangular, chord $c=0.25$ m, span 1 m (aspect ratio 4), flat |
| Spacing | $2c$ from the trailing edge of the fore wing to the leading edge of the hind wing |
| Flow | $U_\infty=1$ m/s, $Re_c=8500$, water |
| Heave | $h=h_0\sin(2\pi ft+\phi)$, $h_0=c$, $St=2fh_0/U_\infty=0.4$, $f=0.8$ Hz, $k=\pi fc/U_\infty=0.63$ |
| Pitch | about the quarter chord, 90° ahead of the heave, $\theta_0=31.5°$: effective incidence 20° at mid-stroke |
| Runs | `single` (fore wing alone), `in_phase` ($\phi=0$), `anti_phase` ($\phi=\pi$) |
| Step; duration | 0.0125 s (100 per cycle); 12 cycles, 15 s |

## Geometry and mesh

`geometry/generate_surface.py` writes the flat wing surface `geometry/wing_surface.json`, 8 chordwise × 18 spanwise panels per half wing, clustered toward the tip ([VLM surfaces](../../../docs/theory/vpm.md#vlm-surfaces-and-wakes)). The positions are given in the frame of the hind wing: the flow comes from $+x$, the hind wing pivots at $x=c/4$ from its leading edge at rest, and the fore wing sits $3c$ upstream. The particles live in $[-7.5,1.5]\times[-1,1]\times[-0.9,0.9]$ m, 24 chords behind the hind wing, with a 1.5 m outflow fringe.

## Boundary and initial conditions

The wings start in the stream with no wake; each sheds its wake from the trailing edge. The first cycles carry the starting vortex down the wake.

## Models and numerics

The wings are thin lifting surfaces: the VLM is inviscid and attached. The wake is a chain of vortex loops, one per half stroke, linked by the tip vortices. Its particles use grid-based diffusion at $h=c/12.5$ with the spectral-cusp eddy viscosity on its lattice and FMM induction ([diffusion and LES](../../../docs/theory/vpm.md#diffusion-and-les)). The loads are averaged over the last six cycles.

## Run

From this directory; the particles run on a GPU (CUDA, Vulkan or Metal).

```bash
./allrun.sh
paraview --state=postprocessing/paraview_state.py
```

`./allrun.sh` runs `single`, `in_phase` and `anti_phase`; it stops if `solution/` or `samples/` already holds a run (delete it with `./allclean.sh --all`). `./allcontinue.sh` resumes the saved backups. For one run, use `python setup.py in_phase`; `--end-time 2.5` runs two cycles as a test. `python -m postprocessing.render_heaving_wings_animation` renders `media/heaving_wings.gif` from the `in_phase` run.

## Results

The forces, moments and motion of each wing are in `samples/<run>/vlm_surface_forces.csv` at every step, the wake planes 1, 4 and 8 chords behind the hind wing in `wake_<n>c` every 0.025 s, and the particle invariants in `flow_integrals.csv`. The ParaView state shows the wings and their wakes, coloured by the wing that shed them, beside the thrust and lift of each wing.

Lagopoulos et al. (2023) computed tandem NACA 0016 foils of aspect ratio 2 to 8 at these kinematics with $\phi=0$: the hind wing produced 1.3–1.45 times the thrust of the fore wing, levelling off near aspect ratio 4, and the tip vortices broke up the shed structures over about $2.5c$ from each tip. In two dimensions Muscutt et al. (2017) found that the hind foil gives from no thrust up to twice the thrust of a single foil, high when it weaves between the fore foil's vortices and low when it intercepts them, with the best and worst phases half a cycle apart. The `in_phase` and `anti_phase` runs take the two ends of that range; the `single` run is the reference without interaction. The values of this case are added once the runs are complete.

## Limits

- The VLM has no leading-edge vortex or stall, so the case resolves the interaction of the shed wake with the hind wing, not the separated flow of thick foils at 20°.
- The wings are flat plates, not the NACA 0016 sections of the reference.

## References

- Lagopoulos, N. S., Weymouth, G. D. & Ganapathisubramani, B. (2023). Effect of aspect ratio on the propulsive performance of tandem flapping foils. *Flow* 3, E1. [doi:10.1017/flo.2022.35](https://doi.org/10.1017/flo.2022.35)
- Muscutt, L. E., Weymouth, G. D. & Ganapathisubramani, B. (2017). Performance augmentation mechanism of in-line tandem flapping foils. *Journal of Fluid Mechanics*. [Open-access copy](https://eprints.soton.ac.uk/414374)
