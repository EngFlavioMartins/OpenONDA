# Wind turbine: the NTNU model rotor with lifting-surface blades

## Problem

The NTNU "Blind Test" model turbine at its design point, with the blades as lifting surfaces (VLM) and the wake as vortex particles. The mean power and thrust are compared with the measurement of Bartl et al. (2018), and the wake is sampled along their traverses.

<p align="center">
  <img src="media/rotor_flow.gif" alt="Three-bladed rotor and vortex-particle wake with thrust and power coefficients" width="800">
</p>

## Parameters

| Quantity | Value |
| --- | --- |
| Rotor | $D=0.894$ m, three blades of the NREL S826, $r=0.055$–0.447 m; no nacelle |
| Operating point | $U_\infty=10$ m/s, $\lambda=\Omega R/U_\infty=6$, $\Omega=134.2$ rad/s |
| Air | $\rho=1.2$ kg/m³, $\nu=1.5\times10^{-5}$ m²/s |
| Particle spacing | $h=12$ mm |
| Step; spin-up; end | $2\times10^{-4}$ s (234 per revolution); three revolutions; 1.35 s, 28.8 revolutions |

## Geometry and mesh

[geometry/blade.py](geometry/blade.py) builds the blade surface `geometry/blade.json`, 32 strips × 6 chordwise panels, from the chord and twist of the Blind Test tables in `reference_data/`, with the sections stacked on their quarter chord ([VLM surfaces](../../../docs/theory/vpm.md#vlm-surfaces-and-wakes)). The lifting surface is flat across the chord, so the camber of the S826 enters through its thin-airfoil zero-lift angle, $\alpha_{L0}=-6.6°$, computed from the camber line of `reference_data/s826_coordinates.csv`: each section is turned by that angle about its quarter chord. The surface starts at the first airfoil row, $r=0.055$ m; inboard the root is a cylinder that carries no lift. The particles fill $[-0.6, 7.6]\times[-1.2,1.2]^2$ m, to about 7 D downstream, with an outflow fringe over 1.5 D.

## Boundary and initial conditions

The rotor starts with no wake in a uniform stream and spins up over three revolutions, so the induction builds with the speed.

## Models and numerics

The blade strips are 12.3 mm wide and the tip sheds a 12 mm wake row per step, both about one particle spacing. The wake uses grid-based diffusion at the particle spacing with the spectral-cusp eddy viscosity on its lattice, the solenoidal projection, FMM induction and a particle limit of 8 million ([diffusion and LES](../../../docs/theory/vpm.md#diffusion-and-les)). Particles weaker than 0.1 s⁻¹ (about $0.01U/D$) are removed.

The coefficients are $C_T=T/(\tfrac12\rho U_\infty^2\pi R^2)$ and $C_P=P/(\tfrac12\rho U_\infty^3\pi R^2)$, the definitions of Bartl et al. (2018).

## Run

From this directory; the particles run on a GPU (CUDA, Vulkan or Metal).

```bash
./allrun.sh
python -m postprocessing.validate
paraview --state=postprocessing/paraview_state.py
```

`./allrun.sh` stops if `solution/` or `samples/` already holds a run; delete it with `./allclean.sh --all`. `./allcontinue.sh` resumes the saved backups. `python setup.py --end-time 0.01 --compute-device cpu` runs a short test on the CPU. `python -m postprocessing.render_rotor_wake_animation` renders `media/rotor_flow.gif`.

## Results

The blade loads are in `samples/rotor/vlm_forces.csv` at every step. The wake is sampled from 0.9 s: traverses `wake_x<N>D_<line>.csv` at 1, 3, 5 and 6 D (horizontal, vertical and both diagonals), planes `wake_plane_x<N>D` and the streamwise lines through the tip and the mid blade. `python -m postprocessing.validate` averages $C_P$ and $C_T$ over the whole revolutions after 0.95 s and prints them beside the measurement and its range in free stream; the table is `analysis/validation_coefficients.csv`. The ParaView state shows the blades and the particle wake beside the thrust and power histories.

## Limits

- The VLM is inviscid and attached: it has no profile drag, stall or laminar separation, which at a chord Reynolds number near $10^5$ lower the power of the real blade.
- There is no nacelle and no tower.
- The measurement was taken in a tunnel with 12.8 % blockage; the free-stream band depends on the blockage correction ([postprocessing/blockage_correction.py](postprocessing/blockage_correction.py)).

## References

- Sætran et al. (2017), the Blind Test 5 invitation, Zenodo [doi:10.5281/zenodo.1218555](https://doi.org/10.5281/zenodo.1218555): blade chord and twist (Table C.1) and S826 coordinates, in `reference_data/`.
- Bartl et al. (2018), *Wind Energ. Sci.* 3, 329–343, [doi:10.5194/wes-3-329-2018](https://doi.org/10.5194/wes-3-329-2018): measured $C_P=0.468$ and $C_T=0.893$ (`reference_data/published_values.csv`, `bartl2018_table2_operating_point.csv`) and the wake traverses at 6 D (`bartl2018_wake_x6D_*.csv`). In free stream these correspond to $C_P=0.36$–0.45 and $C_T=0.76$–0.87.
- Three estimates give that range: Glauert (1935), *Airplane Propellers*, in Durand (ed.), *Aerodynamic Theory* 4; the actuator disc in a closed channel of Barnsley and Wellicome (1990), as given by Bahaj et al. (2007), *Renewable Energy* 32, 407–426; and the actuator-line LES of this rotor by Sarlak et al. (2016), *Renewable Energy* 93, 340–352, [doi:10.1016/j.renene.2016.01.101](https://doi.org/10.1016/j.renene.2016.01.101).
- [reference_data/README.md](reference_data/README.md) describes the files.
