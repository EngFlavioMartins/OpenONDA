# NTNU Blind Test model wind turbine at $\lambda=6$

## Problem

The three-bladed model turbine of the NTNU "Blind Test" workshops (Krogstad and Sætran, NTNU 2011, Blind Test 1), D = 0.894 m with NREL S826 blades, in a uniform stream of 10 m/s at its design tip-speed ratio 6. The blades are meshed inside one FVM box that turns with the rotor; the vortex particles carry the wake in the inertial frame to seven diameters, with an outflow fringe beyond. Both solvers are large-eddy simulations. Power and thrust are compared with the coefficients measured on this rotor in the Blind Test 1 inflow (Bartl et al. 2018), and the wake is sampled on the Blind Test traverses 1, 3 and 5 diameters downstream and at 6 diameters, where Bartl et al. (2018) published the measured wake plane as open data.

## Parameters

| Quantity | Value |
| --- | --- |
| Rotor | $D=0.894$ m ($R=0.447$ m), three blades 120° apart, pitch 0, turning counter-clockwise seen from upstream (about $-x$) |
| Wind; air | $U_\infty=10$ m/s along $+x$, uniform, no inflow turbulence; $\rho=1.2$ kg/m³, $\nu=1.5\times10^{-5}$ m²/s; tip chord Reynolds number $1.05\times10^5$ |
| Rotation | $\lambda=\Omega R/U_\infty=6$, $\Omega=134.2$ rad/s, one revolution 0.0468 s; sin² spin-up over the first three revolutions (0.14 s) |
| End time; statistics window | 1.35 s, 28.8 revolutions, 16,875 intervals, 33,750 FVM steps; 0.95–1.35 s, 8.5 revolutions or 4.5 $D/U_\infty$ (the start-up vortex passes 6 D at about 0.86 s); the analysis takes the whole revolutions 20–28, 0.936–1.311 s |

## Geometry and mesh

The blades take the chord and twist of `reference_data/ntnu_bt_blade_geometry.csv` (30 stations), NREL S826 section of `reference_data/s826_coordinates.csv`, root cylinder of 13.5 mm to r = 0.049 m and a linear transition to the first S826 station at r = 0.055 m; from r = 0.051 m, 6 mm off the nacelle, to the tip, flat caps at both ends. The spinner and nacelle are one body of revolution; there is no tower.

**Geometry.** The planform and section are the published ones; the builder `geometry/blade_geometry.py` lofts each blade from the 30 stations of the table and adds only what the table does not fix. Each of these additions is a choice:

- **Stacking.** The sections are stacked on a straight radial line through their quarter chord, and the cylinder through its centre.
- **Root.** The root cylinder carries the twist of the first S826 station, a flag value in the table.
- **Tip.** Beyond the last station (r = 0.4425 m) the blade keeps that chord and twist to the tip, where it is cut straight.
- **Trailing edge.** The sharp S826 trailing edge gets a flat base of 0.9 mm (2.4 mm inboard of r = 0.075 m, narrowing to 0.9 mm at r = 0.10 m). The thickness is added linearly in chord, half on each side of the camber line. The mesher's wall projection inverts the wall layer over a base narrower than about 1.2 of its cells.

The builder writes `geometry/blade_0.stl`, `blade_1.stl` and `blade_2.stl` at setup. Each surface is checked to be closed: every edge has its opposite, and the surface is outward-oriented with positive volume. Each blade has 43,228 triangles and 94.4 cm³.

| r (m) | Chord (mm) | Thickness (mm) | Cells along the chord |
| --- | --- | --- | --- |
| 0.0675 (root of the S826) | 81.4 | 12.0 | 54 |
| 0.25 (mid) | 43.3 | 6.4 | 29 |
| 0.4425 (tip) | 25.9 | 3.9 | 17, and 2.6 across the thickness |

**Layout: one box for the rotor.** The rotor sits in one square box that turns with it (`fvm.RotatingMotion` about $-x$), with the blades as three wall patches `blade_0`–`blade_2`. The particles stay in the inertial frame, and the coupling geometry is kept in the turning body coordinates ([moving bodies](../../../docs/theory/coupling.md#moving-bodies)).

**Box size.** Each face lies at the transfer layout plus a clearance from the blades and the nacelle. The layout is an inset of 5 h and a blending ramp to 6 h, 11 h = 0.132 m in all. The 8.75 h inset of the cylinder calibration would make the box 1.6 times larger; the documented inset study gives a lift error of −1.67 % at 4 h against −1.42 % at 8.75 h. The clearances are:

- 0.045 m past the tip in every direction of the turning box;
- 0.059 m upstream of the spinner nose;
- 0.052 m downstream of the rear of the nacelle.

The blades lie 14.7 background cells from the nearest face. `python setup.py --check` checks the layout with the coupler's own `validate_transfer_region` and prints these figures.

**Mesh.** `CartesianMesher` builds the octree mesh: background cells $h$, `PatchRefinement` to 0.75 mm over the whole surface of each blade, and 6 mm cells ($h/2$) over the tip-vortex path: an annulus r = 0.40–0.52 m from x = −0.03 to 0.672 m, built from 24 axis-aligned boxes so that it is the same at every rotor angle, stopping 7 $h$ inside the downstream face so the transfer region keeps $h$ cells. The mesh follows these rules, each needed to pass the mesher's checks:

- **One cell size over each blade.** An axis-aligned refinement box crosses a blade turned by 120° or 240° obliquely, and a change of cell size along that line leaves irregular wall edges.
- **Smooth root transition.** The blade blends from the root cylinder to the S826 with a smoothstep between r = 0.046 and 0.058 m (`geometry/blade_geometry.py`); a linear blend leaves sliver cells at the kinks.
- **Root base.** The trailing-edge base stays 2.4 mm thick inboard of r = 0.075 m; thinner bases invert the wall layer or leave fluid-cell centres inside the blade.
- **Centres inside the blade.** The wall faces are flat chords of the curved surface, so at the leading edge and the corners of the root base a thin wall cell can have its centre just inside the surface. The mesher accepts centres up to `inside_centre_tolerance` = 0.15 of the finest cell at the surface (112 µm here) and refuses deeper ones ([mesh checks](../../../docs/theory/fvm.md)); `--mesh-only` prints each centre and its depth.

`python setup.py --mesh-only` (`geometry/premesh.py`) prints the place of every defect that these checks find.

**Hub, nacelle and tower.** The spinner and nacelle of the T2 turbine are modelled as one body of revolution (BT5 invitation Fig. A.2): diameter 90 mm, a hemispherical hub cover with its nose 0.097 m ahead of the rotor plane (the published contour is only "almost semi-spherical"), the cylinder to 0.527 m and a rounded rear of radius 45 mm to 0.572 m, with 1.5 mm cells on its surface. The blades start 6 mm off its surface (r = 0.051 m); the gap holds two cells each of 0.75 and 1.5 mm, which the mesher needs at the junction. The root cylinder there carries no measurable load. The nacelle turns with the mesh, so its wall spins with the rotor; the real nacelle behind the hub stands still, which changes the swirl next to it only. The tower is not modelled: a turning box cannot hold it. The FVM box grows to x = −0.288 to 0.756 m to enclose the nacelle with the clearances, and the 6 mm tip-path ring runs to x = 0.672 m. Its drag is written to `samples/nacelle_forces.csv`, separate from the blade forces.

**Particle domain.** The domain holds the turning box at every angle (corners at r = 0.88 m). The outflow fringe removes the wake beyond 7 D, one diameter past the last measured station.

| Quantity | Value |
| --- | --- |
| FVM box | $[-0.288,0.756]\times[-0.624,0.624]\times[-0.624,0.624]$ m in the frame of the rotor, rotor plane at $x=0$; all six faces on the particle interface |
| Cell and particle spacing | $h=12$ mm ($D/75$) at the interface; 0.75 mm over the whole surface of each blade |
| Particle domain | $[-0.6,7.599]\times[-1.2,1.2]\times[-1.2,1.2]$ m (to 8.5 D), outflow fringe over the last 1.5 D |

## Boundary and initial conditions

The blades and the nacelle are no-slip walls that turn with the mesh. On the six faces of the FVM box the particles supply the normal velocity and the normal gradient of tangential velocity ([mixed boundary condition](../../../docs/theory/coupling.md#boundary-conditions)). The inflow is uniform at 10 m/s with no inflow turbulence, and the rotor spins up with a sin² ramp over the first three revolutions (0.14 s). An outflow fringe removes the wake over the last 1.5 D of the particle domain. The tunnel walls and the tower are not modelled (see Limits).

## Models and numerics

FVM step and coupling interval: $4\times10^{-5}$ s, 1,170 per revolution; two FVM steps per interval of $8\times10^{-5}$ s, 585 per revolution.

**Coupling interval.** A blade wall may move at most a quarter particle spacing per coupling interval relative to the particles next to it. Otherwise the particle wall projection stops the run with `WallCorrectionTooLargeError`. A covered particle moves by at most the smaller of the blade travel and the local half thickness, and the binding radius is r ≈ 0.26 m: there the half thickness is still 3 mm = h/4 and the blade moves at 35 m/s. The interval must therefore stay below 8.6e-5 s. It is 8e-5 s and holds two FVM steps; `--check` computes the largest correction along the span, 2.94 mm at r = 0.27 m. The tip moves 4.8 mm per interval, but its half thickness is 2 mm. Two steps per interval share the cost of the transfer.

**FVM step.** The relative flow at the tip is 61 m/s, so a step of 4e-5 s gives a Courant number of 3.3 in the 0.75 mm blade cells. The largest Courant numbers lie elsewhere: in the partial wall cells (a tenth to a quarter of a full cell) at the corners of the flat trailing-edge base, where the flow turns round the corner at up to 2.5 times the local speed. At full speed they reach about 13 along the outer base, in one or two rows of cells.

**Turbulence models.** The FVM uses the WALE model of Nicoud and Ducros (1999), $C_w=0.325$, whose eddy viscosity vanishes in pure shear and falls as the cube of the wall distance. The equilibrium Smagorinsky model has no wall damping: in the 0.75 mm blade cells $(C_s\Delta)^2\lvert S\rvert$ reaches about 100–170 $\nu$ in the wall cells at full speed, which thickens the blade boundary layer enough to lose most of the power at full speed. The particles use the spectral eddy viscosity of the Kraichnan cusp on the diffusion lattice (`TurbulenceConfig.spectral_cusp()`), the GBD-based LES.

**Solenoidal projection.** The GBD solenoidal projection (`gbd(solenoidal_projection=True)`) removes the divergent part of the lattice vorticity every interval, on the host. It is on by default: without it, stretching amplifies the divergent remainder and the lattice-scale energy of the wake behind the FVM box grows exponentially.

## Run

Run commands from this directory. `./allrun.sh` starts from $t=0$ and refuses to overwrite an earlier run; `./allcontinue.sh` resumes the latest accepted coupled backup; `./allclean.sh --case_name <name>` or `--all` deletes results.

| Command | What it does |
| --- | --- |
| `python setup.py --check` | Writes the STLs, checks that they are closed and that the layout is accepted, and prints clearances, Courant numbers and wall travel. Takes 15 s; no meshing. |
| `python setup.py --mesh-only` | Builds the mesh and stores it as `mesh/coupled_rotor_mesh.npz` with its input hash; the run then finds it in the cache. |
| `python setup.py --resolution coarse` (or `coarser`) | Coarsens every length by 2 (or 4) and thickens the blades to match, into `coarse1/` (or `coarse2/`): a set-up check, not a flow. |
| `--end-time`, `--cores`, `--compute-device` | As named. |

### Run time and memory

The mesh has about 3.8 M cells; meshing takes about 35 GB of RAM and an hour with 24 threads. The run covers 16,875 coupling intervals of two FVM steps each; with 8 FVM ranks and two PIMPLE passes it takes about ten days, most of it in the FVM, and more FVM ranks shorten it. The particle wake grows to 3-4 M particles, about 11 GB of GPU memory at the 8 M capacity. Fields, particles and backups take about 150 GB. A short run (`--end-time 0.0008`, ten intervals) measures the time per interval of the machine at hand; multiply it by 16,875.

### Output

Forces, moment about the rotor centre and `rotational_power` of each blade are written every interval to `samples/blade_forces.csv` (one row per patch). The motion is written every 6 intervals. The wake is sampled from 0.9 s:

- traverses at x/D = 1, 3, 5 and 6 (horizontal, vertical, diagonal and antidiagonal, ±1 D at 4 mm) every 6 intervals, 98 per revolution;
- planes at the same stations (±0.7 m at 6 mm) every 25 intervals, 23 per revolution;
- streamwise lines at r/R = 1 and 0.5 to 6 D.

The particle invariants are written every 12 intervals. 720 FVM and particle frames are written every 6 intervals (3.7°) over the last 0.35 s, 1.004–1.35 s (7.4 revolutions), and a coupled backup every 0.024 s (300 intervals); the coupler keeps every backup.

## Results

`paraview --state=postprocessing/paraview_state.py` shows the blades, the FVM vorticity in the turning box and the particle wake beside the thrust and power histories. The statistics are taken over the whole revolutions 20–28, 0.936–1.311 s.

| File | Content |
| --- | --- |
| `analysis/validation_coefficients.csv` | Revolution means of $C_P$ and $C_T$ after 0.95 s with their standard error, against Bartl et al. (2018) Table 2 and its free-stream band (`python -m postprocessing.validate`) |
| `analysis/wake_x<N>D_<line>.csv` | Mean velocity deficit and $k/U_\infty^2$ on the horizontal and vertical lines at x/D = 1, 3, 5 and 6, in the format of the measured profiles in `reference_data/` |
| `media/rotor_flow.gif` | The last revolutions: FVM vorticity on the plane through the axis, particle vorticity outside the box, the blades |

The coefficients are $C_T=T/(\tfrac12\rho U_\infty^2\pi R^2)$ and $C_P=P/(\tfrac12\rho U_\infty^3\pi R^2)$, the definitions of Bartl et al. The power $P=\mathbf{M}\cdot\boldsymbol{\Omega}$ is the shaft power the fluid delivers, and $T$ is the thrust of the blades alone.

### Reference data

| File | Content | Source | How it was read |
| --- | --- | --- | --- |
| `reference_data/published_values.csv` | $C_P=0.468$ and $C_T=0.893$ at $\lambda=6$, yaw 0, inflow A (uniform, TI 0.23 %, $u_\mathrm{ref}=10$ m/s), with their definitions and conditions | Bartl, Mühle, Schottler, Sætran, Peinke, Adaramola and Hölling (2018), *Wind Energ. Sci.* 3, 329–343, [doi:10.5194/wes-3-329-2018](https://doi.org/10.5194/wes-3-329-2018) (CC-BY-4.0): Table 2 | printed values |
| `reference_data/bartl2018_table2_operating_point.csv` | All of Table 2: inflows A, B and C, yaw 0 and ±30° | as above | printed values |
| `reference_data/bartl2018_inflowA_cp_digitised.csv`, `_ct_digitised.csv` | $C_P(\lambda)$ and $C_T(\lambda)$, yaw 0, inflow A | as above, Fig. 3 | digitised from the raster figure (±0.005 in $C_P$, ±0.01 in $C_T$); method, calibration and the check against Table 2 in `bartl2018.json` |
| `reference_data/ntnu_bt_blade_geometry.csv` | Chord and twist of the blade at 30 radii | Sætran, Mühle, Bartl, Schottler, Hölling and Adaramola (2018), Invitation to Blind Test 5, Zenodo, [doi:10.5281/zenodo.1218555](https://doi.org/10.5281/zenodo.1218555): Table C.1, the blade of turbine T2, used in Blind Tests 1–4 | text layer of the PDF, typed and compared with an independent parse; provenance in `ntnu_bt_geometry.json` |
| `reference_data/s826_coordinates.csv` | NREL S826 coordinates | as above, Table B.1 (Somers 2005, NREL/SR-500-36344) | as above |
| `reference_data/ntnu_bt_geometry.json`, `bartl2018.json` | Provenance: sources, retrieval dates, hub, nacelle, tower and tunnel dimensions, notes | | |

Table 3 of the Blind Test 1 report (Krogstad and Lund) has the same chord and twist; the Blind Test 5 invitation states that its rotor is that of turbine T2, the rotor of Blind Tests 1–4. Bartl et al. measured on this rotor in the same NTNU tunnel. Their inflow A is the low-turbulence uniform inflow of Blind Test 1. The torque was measured on a separate rig with bearing friction subtracted, and no blockage correction was applied. The Blind Test 1 measurements themselves (Krogstad and Eriksen 2013, *Renew. Energy* 50, 325–333) are behind a paywall and only plotted. A later study quotes them as $C_P=0.45$, $C_T=0.9$ (arXiv:2406.09993, Sect. 3), consistent with Table 2 within the rounding.

No tabulated wake traverses of Blind Test 1 are openly available. The measured wake at 6 D comes from the open data of Bartl et al. (2018), Zenodo [doi:10.5281/zenodo.1193656](https://doi.org/10.5281/zenodo.1193656) (CC-BY-NC-4.0), file `all_means.mat`, case `NTNU.NoGrid.D6.zero`: the same rotor at $\lambda=6$ in inflow A, a 17 × 21 two-component LDA grid at 90 mm spacing. `reference_data/bartl2018_wake_x6D_horizontal.csv` and `_vertical.csv` hold its lines through the rotor centre, with $k=(\overline{u'u'}+2\overline{v'v'})/2$ because the LDA has no third component; provenance in `bartl2018_wake.json`. `postprocessing/validate.py` writes the computed profiles in the same format as the measured ones, so Blind Test 1 profiles can be added beside them as `reference_data/bt1_wake_x<N>D_<line>.csv` (columns `r_over_R,velocity_deficit,tke`, $r$ signed along the line, deficit $1-u/U_\infty$, $k/U_\infty^2$). The measured bypass flow at 6 D runs at 1.03–1.13 $U_\mathrm{ref}$ from the tunnel blockage, which the unbounded particle domain does not have.

**Blockage.** The run is in free stream; the measurements are not corrected for the 12.8 % blockage of the closed tunnel. The tunnel walls cannot be modelled in this run: the particle solver has slip images in one direction only (the z slab of the spanwise cases), and a duct needs a second family of images with the diffusion, remeshing and FVM boundary velocities to match. `postprocessing/blockage_correction.py` corrects the measured coefficients to free stream with Glauert's correction and with the closed-channel actuator disc of Barnsley and Wellicome (1990) in the form of Bahaj et al. (2007, *Renew. Energy* 32, 407–426). At $C_T=0.893$ they give $U_F/U_T=1.087$ and 1.053, so $C_P=0.364$–0.401 and $C_T=0.755$–0.805; `postprocessing/validate.py` gives the band of all three corrections beside the uncorrected values. The channel disc puts the bypass at 1.095 $U_T$, within the 1.03–1.13 $U_\mathrm{ref}$ measured at 6 D. Glauert's correction over-corrects as $C_T$ approaches 1. The actuator-line LES of Sarlak et al. (2016, *Renew. Energy* 93, 340–352) of this rotor between symmetry walls finds a much smaller effect: at $\lambda=6$, $C_P$ 0.54 and $C_T$ 0.83 at $B=0.2$ against 0.50 and 0.80 at $B=0.02$ (Figs 13 and 14, digitised to ±0.01). Interpolated to $B=0.128$ this scales the measurement to $C_P=0.447$ and $C_T=0.873$, the third estimate of the band. Their $B=0.2$ run misses the measurement by +0.07 in $C_P$ and −0.05 in $C_T$, so only the ratio is used. The band is therefore wide: $C_P$ 0.36–0.45 and $C_T$ 0.76–0.87. $C_T$ is the firmer comparison. The wake deficit of the measurement is plotted against its own bypass speed, the mean of $u$ beyond 1.5 R.

## Limits

**Resolution, where it is short.** The S826 runs at a chord Reynolds number of about $10^5$. The laminar boundary layer at the tip trailing edge is about 0.4 mm thick (about 1 mm if turbulent), about half a 0.75 mm blade cell. There is no wall model. With 0.75 mm cells the first-cell centre lies at $y^+\approx27$ (mid blade) to 50 (tip) for laminar skin friction, and up to about 80 at the tip for turbulent friction. The boundary layer, its laminar separation bubble and the skin friction are therefore not resolved: the blade drag, and with it $C_P$, carries an error of several per cent. $C_T$ and the near-wake circulation are set mostly by the pressure loading, which 35–108 cells along the chord capture better. The particle spacing of 12 mm puts 4.5 particles across the root chord and about 37 across the rotor radius. The tip vortices, whose cores are a few millimetres in the experiment, are carried at the scale $h$ and diffuse faster than measured over 5 D. This case resolves the wake deficit and its recovery, not the tip-vortex cores.

**Tunnel.** The tunnel walls are not modelled. The rotor fills 12.8 % of the tunnel section and the measurements are not corrected for it, so $C_P$ and $C_T$ measured in the tunnel are expected to lie above their free-stream values by a few per cent. Sarlak et al. (2016) find blockage effects above a ratio of 0.05 near the design $\lambda$.

The hub and tower affect the validation as follows:

- **At x/D = 1** the measured deficit near the axis includes the tower wake, which this case does not have. Compare inside $|r|/R\lesssim0.2$ with that in mind.
- **Thrust.** The measured $C_T$ may include the drag of the nacelle and tower (Bartl et al. do not say). The open dataset of the same rotor gives $c_T=0.87$ after subtracting it (inflow not stated), against 0.893 in Table 2.
- **Power.** Only the root annulus is affected. By the BEM of the table below, the blade inboard of r = 0.126 m carries 6 % of the power, and the part next to the hub cover carries a small fraction of that.

**One box.** The rotor turns in one FVM box. Three boxes, one per blade, do not fit, for two reasons.

1. **They would have to cut the blades at the root.** The replacement regions of several FVM domains must stay apart, and a wall must keep 8 background cells from every coupling face. Near the axis the three blade boxes then overlap unless each starts a root cut away from the axis:

   | $h$ | Root cut (m) | Share of $R$ | Thrust lost inside the cut (BEM) | Power lost inside the cut (BEM) |
   | --- | --- | --- | --- | --- |
   | 6 mm | 0.126 | 28 % | 4.6 % | 6.1 % |
   | 8 mm | 0.152 | 34 % | 7.6 % | 10.0 % |
   | 10 mm | 0.176 | 39 % | 10.9 % | 14.2 % |
   | 12 mm | 0.202 | 45 % | – | – |

   The BEM uses the XFoil polar of the Blind Test 5 invitation. The cut would also move the root vortex and the hub-region deficit that the wake traverses measure.

2. **The blade azimuths would need a solver change.** `RotatingMotion` has no starting angle. Placing blades 1 and 2 at 120° and 240° through `MeshMotion` rotates their meshes, but the coupler takes the placed coordinates as body coordinates (`coupler/frame.py`). Their boxes would then not be axis-aligned in the coupler's frame.

The single box needs no solver change and keeps the whole blade and its root vortex. Its cost is the background cells between the blades.

## References

- Bartl, Mühle, Schottler, Sætran, Peinke, Adaramola and Hölling (2018). Wind Energ. Sci. 3, 329-343. [doi:10.5194/wes-3-329-2018](https://doi.org/10.5194/wes-3-329-2018). Open data: [doi:10.5281/zenodo.1193656](https://doi.org/10.5281/zenodo.1193656).
- Sætran, Mühle, Bartl, Schottler, Hölling and Adaramola (2018). Invitation to Blind Test 5. Zenodo, [doi:10.5281/zenodo.1218555](https://doi.org/10.5281/zenodo.1218555).
- Krogstad and Sætran (2011). Blind Test 1, NTNU.
- Krogstad and Eriksen (2013). Renew. Energy 50, 325-333.
- Somers (2005). NREL/SR-500-36344.
- Nicoud and Ducros (1999), the WALE model.
- Sarlak et al. (2016). Renew. Energy 93, 340-352.
- Bahaj et al. (2007). Renew. Energy 32, 407-426.
- Barnsley and Wellicome (1990), the closed-channel actuator disc.
