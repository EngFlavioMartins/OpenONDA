# Flat plate: bound circulation and a particle wake

Compare a stationary plate in inclined flow with the same plate moving through still fluid. The case tests VLM loading, wake shedding and frame agreement. See [surface mesh setup and VLM assumptions](../../../docs/vpm.md#vlm-surfaces-and-wakes) and [diffusion and LES](../../../docs/vpm.md#diffusion-and-les).

| Quantity | Value |
| --- | --- |
| Chord; span | 1 m; 10 m |
| Speed; density; viscosity | 10 m/s; 1 kg/m³; 0.01 m²/s, $Re_c=1000$ |
| Panels | 8 chordwise and 14 spanwise per half-span, growing by 4 toward the tips |
| Angles of attack | −10° to 15°, in the static and the moving frame |
| Step; travel | 0.0125 s; 24 chord lengths |

## Physics and numerical model

The inputs are at the top of [setup.py](setup.py): chord $c=1$ m, span $b=10$ m, reference speed $U=10$ m/s, density $\rho=1$ kg/m³ and viscosity $\nu=0.01$ m²/s, so $Re_c=Uc/\nu=1000$.

The generated surface has 8 chordwise and 14 spanwise panels per half-span, with geometric spacing ratio 4 toward the end. Change these counts, chord and span to create a new rectangular wing. The static plate remains at $x=0$ to 1 m while flow travels toward positive $x$. The moving plate accelerates toward negative $x$, with a 0.12 s ramp, and leaves the wake behind its trailing edge.

The wake uses Gaussian particles, fast-multipole (FMM) induction and transposed stretching. Viscous diffusion runs on a grid-based (GBD) lattice whose spacing equals the convected row length, $h=U\Delta t=0.125$ m, and the spectral-cusp LES adds its eddy viscosity on the same lattice. The case needs a GPU. `wake_core_overlap=2.5` sets trailing and transverse wake cores from the larger span spacing or convected row length. The step is 0.0125 s; each plate travels 24 chord lengths (2.4 s static, approximately 2.46 s moving). Loads include the unsteady pressure contribution from changing bound potential jump.

## Run

Run commands from this directory.

```bash
python setup.py --mode static --angle 5
python setup.py --mode moving --angle 5
```

The cases run on the CPU (`compute_device="cpu"` in `setup.py`).

`./allrun.sh` stops if `solution/` or `samples/` already holds a run; delete it with `./allclean.sh --all`. It runs ten angles in each frame, from −10° to 15°. `./allcontinue.sh` resumes the saved backups. `python -m postprocessing.render_flat_plate_animation` renders the animation `media/flat_plate_wake.gif`.

## Results

Force, spanwise/chordwise loading and flow-integral CSVs are in `samples/exp_<mode>_aoa<angle>/`. `paraview --state=postprocessing/paraview_state.py` opens the plate and its particle wake beside the lift and drag histories (moving plate at 12° by default; set `CASE` at its top for another run); VLM+VPM backups are written every 0.5 s.

The lift, induced drag and pitching moment histories of each frame are in `vlm_forces.csv`, the spanwise loading in `vlm_spanwise_flat_plate.csv` and the panel circulation and velocities in `vlm_chordwise_flat_plate.csv`. Average the final five chord lengths for the steady polar. The reference is rectangular-wing lifting-line theory, an attached-flow, small-incidence, high-aspect-ratio approximation. `media/flat_plate_wake.gif` animates the wake of the moving plate at 12° from rest, with its lift and drag coefficients; that case writes a particle frame every quarter chord of travel.

Refine the panels, the time step and the particle cores together before treating the polar as converged. VLM does not resolve skin friction, boundary layers, stall or separation; the 15° case does not validate those effects.
