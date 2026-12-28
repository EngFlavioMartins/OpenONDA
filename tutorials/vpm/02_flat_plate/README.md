# Flat plate: bound circulation and a particle wake

## Problem

A stationary plate in an inclined stream is compared with the same plate moving through still fluid. The case tests the vortex-lattice (VLM) loading, the shedding of the particle wake and the agreement between the two frames.

<p align="center">
  <img src="media/flat_plate_wake.gif" alt="Particle wake and force coefficients for a moving flat plate" width="700">
</p>

## Parameters

| Quantity | Value |
| --- | --- |
| Chord $c$; span $b$ | 1 m; 10 m |
| Speed; density; kinematic viscosity | 10 m/s; 1 kg/m³; 0.01 m²/s, $Re_c=1000$ |
| Angles of attack | −10° to 15°, in the static and the moving frame |
| Step; travel | 0.0125 s; 24 chord lengths |

## Geometry and mesh

`setup.py` writes the plate surface of a run into `geometry/surfaces/`: 8 chordwise and 14 spanwise panels per half-span, the spanwise panels growing by a factor 4 toward the tips ([VLM surfaces](../../../docs/theory/vpm.md#vlm-surfaces-and-wakes)). Change the counts, chord and span in `setup.py` for another rectangular wing.

## Boundary and initial conditions

The static plate stays at $x=0$ to 1 m while the stream moves toward positive $x$. The moving plate accelerates toward negative $x$ from rest over a ramp of 0.6 chord lengths and leaves its wake behind the trailing edge. The flow starts with no particles; the wake is shed from the trailing edge.

## Models and numerics

The wake uses Gaussian particles, fast-multipole (FMM) induction and transposed stretching. Viscous diffusion runs on a grid-based (GBD) lattice whose spacing equals the convected row length, $h=U\Delta t=0.125$ m, and the spectral-cusp LES adds its eddy viscosity on the same lattice ([diffusion and LES](../../../docs/theory/vpm.md#diffusion-and-les)). The loads include the unsteady pressure from the changing bound potential jump. Each plate travels 24 chord lengths (2.4 s static, about 2.46 s moving).

## Run

From this directory:

```bash
python setup.py --mode static --angle 5
python setup.py --mode moving --angle 5
paraview --state=postprocessing/paraview_state.py
```

The particles run on a GPU (CUDA, Vulkan or Metal); `--end-time 0.1 --compute-device cpu` runs a short test on the CPU. `./allrun.sh` runs ten angles in each frame, from −10° to 15°; it stops if `solution/` or `samples/` already holds a run (delete it with `./allclean.sh --all`). `./allcontinue.sh` resumes the saved backups. `python -m postprocessing.render_flat_plate_animation` renders `media/flat_plate_wake.gif`.

## Results

Force, spanwise and chordwise loading and flow-integral CSVs are in `samples/exp_<mode>_aoa<angle>/`: the lift, induced drag and pitching moment histories in `vlm_forces.csv`, the spanwise loading in `vlm_spanwise_flat_plate.csv` and the panel circulation and velocities in `vlm_chordwise_flat_plate.csv`. Average the final five chord lengths for the steady polar. The ParaView state opens the plate and its particle wake beside the lift and drag histories (moving plate at 12° by default; set `RUN` at its top or the environment variable `OPENONDA_RUN` for another run). `media/flat_plate_wake.gif` animates the wake of the moving plate at 12° from rest, with its lift and drag coefficients; that case writes a particle frame every quarter chord of travel.

## Limits

- The VLM does not resolve skin friction, boundary layers, stall or separation; the 15° case does not validate those effects.
- Refine the panels, the time step and the particle cores together before treating the polar as converged.

## References

- Compare the steady polar with lifting-line theory for a rectangular wing, which holds for attached flow, small incidence and a high aspect ratio.
