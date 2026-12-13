# Wind turbine: the NTNU model rotor with lifting-surface blades

The NTNU "Blind Test" model turbine at its design point, with the blades as lifting surfaces (VLM) and the wake as vortex particles. Rotor, operating point, wake lattice, LES, spin-up, run length and wake samples are those of the [coupled rotor](../../coupled_fvm_vpm/06_rotor_flow/README.md), where the FVM resolves the blades in a turning box, so the two wakes can be compared directly. See [VLM](../../../docs/vpm.md#vlm-surfaces-and-wakes) and [diffusion and LES](../../../docs/vpm.md#diffusion-and-les).

| Quantity | Value |
| --- | --- |
| Rotor | D = 0.894 m, three blades of the NREL S826, r = 0.055–0.447 m; no nacelle |
| Operating point | $U_\infty=10$ m/s, $\lambda=\Omega R/U_\infty=6$, $\Omega=134.2$ rad/s; air, $\rho=1.2$ kg/m³, $\nu=1.5\times10^{-5}$ m²/s |
| Blade | 32 strips × 6 chordwise panels; chord and twist of the Blind Test tables |
| Wake | Grid-based diffusion at $h=12$ mm with the spectral-cusp LES; to 7 D, outflow fringe over 1.5 D |
| Step; spin-up; end | $2\times10^{-4}$ s (234 per revolution); three revolutions; 1.35 s, 28.8 revolutions |

## Physics and numerical model

The inputs are at the top of [setup.py](setup.py). [geometry/blade.py](geometry/blade.py) builds the blade surface `geometry/blade.json` from the chord and twist of the Blind Test 5 invitation (Sætran et al. 2017, Zenodo [doi:10.5281/zenodo.1218555](https://doi.org/10.5281/zenodo.1218555), Table C.1, in `reference_data/`), with the sections stacked on their quarter chord as in the coupled rotor. The lifting surface is flat across the chord, so the camber of the S826 enters through its thin-airfoil zero-lift angle, $\alpha_{L0}=-6.6°$, computed from the camber line of `s826_coordinates.csv`: each section is turned by that angle about its quarter chord. The surface starts at the first airfoil row, $r=0.055$ m; inboard the root is a cylinder that carries no lift. The VLM is inviscid and attached: it has no profile drag, stall or laminar separation, which at a chord Reynolds number near $10^5$ lower the power of the real blade.

The blade strips are 12.3 mm wide and the tip sheds a 12 mm wake row per step, both about one particle spacing. The wake uses grid-based diffusion at the particle spacing of the coupled rotor with the spectral-cusp eddy viscosity on its lattice, the solenoidal projection, FMM induction and a particle limit of 8 million. The rotor spins up over three revolutions, as the coupled rotor, so the induction builds with the speed.

The coefficients are $C_T=T/(\tfrac12\rho U_\infty^2\pi R^2)$ and $C_P=P/(\tfrac12\rho U_\infty^3\pi R^2)$, the definitions of Bartl et al. (2018). The measured values, $C_P=0.468$ and $C_T=0.893$ in a tunnel with 12.8 % blockage, correspond to $C_P=0.36$–0.45 and $C_T=0.76$–0.87 in free stream; the coupled rotor's README gives the three corrections ([postprocessing/blockage_correction.py](postprocessing/blockage_correction.py)).

## Run

Run commands from this directory. The particles run on a GPU (CUDA, Vulkan or Metal).

```bash
./allrun.sh
python -m postprocessing.validate
paraview --state=postprocessing/paraview_state.py
```

`./allrun.sh` stops if `solution/` or `samples/` already holds a run; delete it with `./allclean.sh --all`. `./allcontinue.sh` resumes the saved backups. `python setup.py --end-time 0.1` runs a short test. `python -m postprocessing.render_rotor_wake_animation` renders the animation `media/rotor_flow.gif`.

## Results

The blade loads are in `samples/rotor/vlm_forces.csv` at every step. The wake is sampled as in the coupled rotor from 0.9 s: traverses `wake_x<N>D_<line>.csv` at 1, 3, 5 and 6 D (horizontal, vertical and both diagonals), planes `wake_plane_x<N>D` and the streamwise lines through the tip and the mid blade. `python -m postprocessing.validate` averages $C_P$ and $C_T$ over the whole revolutions after 0.95 s and prints them against the measurement, its free-stream band and, when its analysis is there, the coupled rotor. The ParaView state shows the blades and the particle wake beside the thrust and power histories.

To be filled from the run.
