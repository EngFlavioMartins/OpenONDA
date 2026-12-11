# NTNU Blind Test model wind turbine at $\lambda=6$

The three-bladed model turbine of the NTNU "Blind Test" workshops (Krogstad and Sætran, NTNU 2011, Blind Test 1), D = 0.894 m with NREL S826 blades, in a uniform stream of 10 m/s at its design tip-speed ratio 6. The blades are meshed inside one FVM box that turns with the rotor; the vortex particles carry the wake in the inertial frame to seven diameters, with an outflow fringe beyond. Both solvers are large-eddy simulations. Power and thrust are compared with the coefficients measured on this rotor in the Blind Test 1 inflow (Bartl et al. 2018), and the wake is sampled on the Blind Test traverses 1, 3 and 5 diameters downstream and at 6 diameters, where Bartl et al. (2018) published the measured wake plane as open data.

| Quantity | Value |
| --- | --- |
| Rotor | $D=0.894$ m ($R=0.447$ m), three blades 120° apart, pitch 0, turning counter-clockwise seen from upstream (about $-x$) |
| Blades | Chord and twist of `assets/references/ntnu_bt_blade_geometry.csv` (30 stations), NREL S826 section of `assets/references/s826_coordinates.csv`, root cylinder of 13.5 mm to r = 0.049 m and a linear transition to the first S826 station at r = 0.055 m; from r = 0.051 m, 6 mm off the nacelle, to the tip, flat caps at both ends; spinner and nacelle as one body of revolution, no tower (Hub, nacelle and tower) |
| Wind; air | $U_\infty=10$ m/s along $+x$, uniform, no inflow turbulence; $\rho=1.2$ kg/m³, $\nu=1.5\times10^{-5}$ m²/s; tip chord Reynolds number $1.05\times10^5$ |
| Rotation | $\lambda=\Omega R/U_\infty=6$, $\Omega=134.2$ rad/s, one revolution 0.0468 s; sin² spin-up over the first three revolutions (0.14 s) |
| FVM box | $[-0.288,0.756]\times[-0.624,0.624]\times[-0.624,0.624]$ m in the frame of the rotor, rotor plane at $x=0$; all six faces on the particle interface |
| Cell and particle spacing | $h=12$ mm ($D/75$) at the interface; 0.75 mm over the whole surface of each blade |
| FVM step; coupling interval | $4\times10^{-5}$ s, 1,170 per revolution; two FVM steps per interval of $8\times10^{-5}$ s, 585 per revolution |
| Particle domain | $[-0.6,7.599]\times[-1.2,1.2]\times[-1.2,1.2]$ m (to 8.5 D), outflow fringe over the last 1.5 D |
| End time; statistics window | 1.35 s, 28.8 revolutions, 16,875 intervals, 33,750 FVM steps; 0.95–1.35 s, 8.5 revolutions or 4.5 $D/U_\infty$ (the start-up vortex passes 6 D at about 0.86 s); the analysis takes the whole revolutions 20–28, 0.936–1.311 s |

## Physics and numerical model

**Geometry.** The planform and section are the published ones; the builder `assets/blade_geometry.py` lofts each blade from the 30 stations of the table and adds only what the table does not fix. Each of these additions is a choice:

- **Stacking.** The sections are stacked on a straight radial line through their quarter chord, and the cylinder through its centre.
- **Root.** The root cylinder carries the twist of the first S826 station, a flag value in the table.
- **Tip.** Beyond the last station (r = 0.4425 m) the blade keeps that chord and twist to the tip, where it is cut straight.
- **Trailing edge.** The sharp S826 trailing edge gets a flat base of 0.9 mm (2.4 mm inboard of r = 0.075 m, narrowing to 0.9 mm at r = 0.10 m). The thickness is added linearly in chord, half on each side of the camber line. The mesher's wall projection inverts the wall layer over a base narrower than about 1.2 of its cells.

The builder writes `assets/blade_0.stl`, `blade_1.stl` and `blade_2.stl` at setup. Each surface is checked to be closed: every edge has its opposite, and the surface is outward-oriented with positive volume. Each blade has 43,228 triangles and 94.4 cm³.

| r (m) | Chord (mm) | Thickness (mm) | Cells along the chord |
| --- | --- | --- | --- |
| 0.0675 (root of the S826) | 81.4 | 12.0 | 54 |
| 0.25 (mid) | 43.3 | 6.4 | 29 |
| 0.4425 (tip) | 25.9 | 3.9 | 17, and 2.6 across the thickness |

**Layout: one box for the rotor.** The rotor sits in one square box that turns with it (`fvm.RotatingMotion` about $-x$), with the blades as three wall patches `blade_0`–`blade_2`. The particles stay in the inertial frame, and the coupling geometry is kept in the turning body coordinates ([moving bodies](../../../docs/coupling.md#moving-bodies)). Three boxes, one per blade, were the preferred layout, but they do not fit for two reasons.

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

**Box size.** Each face lies at the transfer layout plus a clearance from the blades and the nacelle. The layout is an inset of 5 h and a blending ramp to 6 h, 11 h = 0.132 m in all. The 8.75 h inset of the cylinder calibration would make the box 1.6 times larger; the documented inset study gives a lift error of −1.67 % at 4 h against −1.42 % at 8.75 h. The clearances are:

- 0.045 m past the tip in every direction of the turning box;
- 0.059 m upstream of the spinner nose;
- 0.052 m downstream of the rear of the nacelle.

The blades lie 14.7 background cells from the nearest face. `python setup.py --check` checks the layout with the coupler's own `validate_transfer_region` and prints these figures.

**Coupling interval.** A blade wall may move at most a quarter particle spacing per coupling interval relative to the particles next to it. Otherwise the particle wall projection stops the run with `WallCorrectionTooLargeError`. A covered particle moves by at most the smaller of the blade travel and the local half thickness, and the binding radius is r ≈ 0.26 m: there the half thickness is still 3 mm = h/4 and the blade moves at 35 m/s. The interval must therefore stay below 8.6e-5 s. It is 8e-5 s and holds two FVM steps; `--check` computes the largest correction along the span, 2.94 mm at r = 0.27 m. The tip moves 4.8 mm per interval, but its half thickness is 2 mm. Two steps per interval share the cost of the transfer, about 20 s per interval in the pre-run.

**FVM step.** The relative flow at the tip is 61 m/s, so a step of 4e-5 s gives a Courant number of 3.3 in the 0.75 mm blade cells. The largest Courant numbers lie elsewhere: in the partial wall cells (a tenth to a quarter of a full cell) at the corners of the flat trailing-edge base, where the flow turns round the corner at up to 2.5 times the local speed. In the pre-run, with the blades still at rest, they carried 5–6 at 5e-5 s; at full speed they reach about 13 at 4e-5 s along the outer base, in one or two rows of cells. The earlier rotor ran at a tip Courant number of about 2 with three outer PIMPLE passes; this case runs two (Cost), and the first 0.05 s of the run is the check (Run, spin-up check).

**Turbulence models.** The FVM uses the WALE model of Nicoud and Ducros (1999), $C_w=0.325$, whose eddy viscosity vanishes in pure shear and falls as the cube of the wall distance (`--fvm-closure` chooses another). The equilibrium Smagorinsky model has no wall damping: in the 0.75 mm blade cells $(C_s\Delta)^2\lvert S\rvert$ reaches about 100–170 $\nu$ in the wall cells at full speed, and in the spin-up tests of 10 Dec it gave negative power at full speed (C_T 0.55, −12 W at 0.05 s, against 0.63 and 63 W with WALE). `--fvm-closure dns` takes no model. The particles use the spectral eddy viscosity of the Kraichnan cusp on the diffusion lattice (`TurbulenceConfig.spectral_cusp()`), the GBD-based LES.

**Solenoidal projection.** The GBD solenoidal projection (`gbd(solenoidal_projection=True)`) removes the divergent part of the lattice vorticity every interval, on the host. It is on by default: in the 3-revolution spin-up test of 10 Dec (before it was on) the lattice-scale energy of the wake behind the FVM box grew exponentially from t ≈ 0.06 s, doubling every 1.5 ms, until the run was stopped at 0.091 s. This is the stretching instability of the divergent remainder that the oscillating cylinder (04) and the pitching airfoil (07) had before the projection. `--no-solenoidal-projection` turns it off.

**Particle domain.** The domain holds the turning box at every angle (corners at r = 0.88 m). The outflow fringe removes the wake beyond 7 D, one diameter past the last measured station.

**Hub, nacelle and tower.** The spinner and nacelle of the T2 turbine are modelled as one body of revolution (BT5 invitation Fig. A.2): diameter 90 mm, a hemispherical hub cover with its nose 0.097 m ahead of the rotor plane (the published contour is only "almost semi-spherical"), the cylinder to 0.527 m and a rounded rear of radius 45 mm to 0.572 m, with 1.5 mm cells on its surface. The blades start 6 mm off its surface (r = 0.051 m): overlapping the two closed surfaces left irregular wall edges at the junction in the mesher, and narrower gaps next to 3 mm nacelle cells left faces sharing two edges beside the roots (tests of 11 Dec); 6 mm holds two cells each of 0.75 and 1.5 mm. The root cylinder there carries no measurable load. The nacelle turns with the mesh, so its wall spins with the rotor; the real nacelle behind the hub stands still, which changes the swirl next to it only. The tower is not modelled: a turning box cannot hold it. The FVM box grows to x = −0.288 to 0.756 m to enclose the nacelle with the clearances, and the 6 mm tip-path ring runs to x = 0.672 m. Its drag is written to `samples/nacelle_forces.csv`, separate from the blade forces. The effects on validation:

- **At x/D = 1** the measured deficit near the axis includes the tower wake, which this case does not have. Compare inside $|r|/R\lesssim0.2$ with that in mind.
- **Thrust.** The measured $C_T$ may include the drag of the nacelle and tower (Bartl et al. do not say). The open dataset of the same rotor gives $c_T=0.87$ after subtracting it (inflow not stated), against 0.893 in Table 2.
- **Power.** Only the root annulus is affected. By the BEM above, the blade inboard of r = 0.126 m carries 6 % of the power, and the part next to the hub cover carries a small fraction of that.

**Tunnel.** The tunnel walls are not modelled either. The rotor fills 12.8 % of the tunnel section and the measurements are not corrected for it, so $C_P$ and $C_T$ measured in the tunnel are expected to lie above their free-stream values by a few per cent. Sarlak et al. (2016) find blockage effects above a ratio of 0.05 near the design $\lambda$.

**Resolution, where it is short.** The S826 runs at a chord Reynolds number of about $10^5$. The laminar boundary layer at the tip trailing edge is about 0.4 mm thick (about 1 mm if turbulent), about half a 0.75 mm blade cell. There is no wall model. With 0.75 mm cells the first-cell centre lies at $y^+\approx27$ (mid blade) to 50 (tip) for laminar skin friction, and up to about 80 at the tip for turbulent friction. The boundary layer, its laminar separation bubble and the skin friction are therefore not resolved: the blade drag, and with it $C_P$, carries an error of several per cent. $C_T$ and the near-wake circulation are set mostly by the pressure loading, which 35–108 cells along the chord capture better. The particle spacing of 12 mm puts 4.5 particles across the root chord and about 37 across the rotor radius. The tip vortices, whose cores are a few millimetres in the experiment, are carried at the scale $h$ and diffuse faster than measured over 5 D. This case resolves the wake deficit and its recovery, not the tip-vortex cores.

**Mesh.** `CartesianMesher` builds the octree mesh: background cells $h$, `PatchRefinement` to 0.75 mm over the whole surface of each blade, and 6 mm cells ($h/2$) over the tip-vortex path: an annulus r = 0.40–0.52 m from x = −0.03 to 0.672 m, built from 24 axis-aligned boxes so that it is the same at every rotor angle, stopping 7 $h$ inside the downstream face so the transfer region keeps $h$ cells (Flavio, 10 Dec: in the spin-up test the tip cores spread to about 50 mm, 4 $h$, on 12 mm cells before reaching the particles). The settings came from one-blade and three-blade meshes at full resolution, listed under Verification. Each failure below was found by one of the mesher's checks:

- **Refinement boxes.** The first layout put 1.5 mm cells on the blades and axis-aligned boxes of 0.75 mm cells over the first 5 % and the last 15 % of the chord. It meshed blade 0, which lies along $y$, but blades 1 and 2 left 9–15 irregular wall edges each (30 in the three-blade mesh), every one on a box face: an axis-aligned face crosses a blade turned by 120° or 240° obliquely, and the change of cell size along that line breaks the wall. One cell size over the whole blade removes every such crossing.
- **Earlier box layouts (blade 0).** Base-only boxes left wall faces sharing two edges on the thin aft wedge (x/c = 0.88, r = 0.265 m); boxes from 75 % or 90 % of the chord left irregular wall edges at r ≈ 0.09 m; without the leading-edge boxes, 21 fluid cells along the leading edge kept their centre inside the blade.
- **Root transition.** The published linear blend from the cylinder to the S826 between r = 0.049 and 0.055 m swept the trailing edge 24 mm aft over 6 mm of span between two kinks, and left sliver cells there. It is now a smoothstep blend between r = 0.046 and 0.058 m (`assets/blade_geometry.py`).
- **Root base.** With 0.75 mm cells, a root base of 1.5 mm inverted the wall layer at the root of blade 0, and one of 0.9 mm left a fluid-cell centre 0.22 mm inside the blade; the base stays 2.4 mm inboard of r = 0.075 m. A smooth (PCHIP) spanwise planform with a 0.9 mm base everywhere left 26–103 centres inside each blade.
- **Centres inside the blade.** The wall faces are flat chords of the curved surface, so at the leading edge (radius about 0.3 mm) and at the corners of the root base they lie slightly inside it, and a thin wall cell can have its centre between its wall face and the surface. 8, 3 and 2 such centres remain on blades 0, 1 and 2, 0–106 µm inside against 750 µm cells, and every geometry change above moved them rather than removing them. The mesher accepts centres up to `inside_centre_tolerance` = 0.15 of the finest cell at the surface (112 µm here) and refuses deeper ones ([mesh checks](../../../docs/fvm.md)); `--mesh-only` prints each centre and its depth.

`python setup.py --mesh-only` (`assets/premesh.py`) prints the place of every defect that these checks find.

## Reference data

| File | Content | Source | How it was read |
| --- | --- | --- | --- |
| `assets/published_values.csv` | $C_P=0.468$ and $C_T=0.893$ at $\lambda=6$, yaw 0, inflow A (uniform, TI 0.23 %, $u_\mathrm{ref}=10$ m/s), with their definitions and conditions | Bartl, Mühle, Schottler, Sætran, Peinke, Adaramola and Hölling (2018), *Wind Energ. Sci.* 3, 329–343, [doi:10.5194/wes-3-329-2018](https://doi.org/10.5194/wes-3-329-2018) (CC-BY-4.0): Table 2 | printed values |
| `assets/references/bartl2018_table2_operating_point.csv` | All of Table 2: inflows A, B and C, yaw 0 and ±30° | as above | printed values |
| `assets/references/bartl2018_inflowA_cp_digitised.csv`, `_ct_digitised.csv` | $C_P(\lambda)$ and $C_T(\lambda)$, yaw 0, inflow A | as above, Fig. 3 | digitised from the raster figure (±0.005 in $C_P$, ±0.01 in $C_T$); method, calibration and the check against Table 2 in `bartl2018.json` |
| `assets/references/ntnu_bt_blade_geometry.csv` | Chord and twist of the blade at 30 radii | Sætran, Mühle, Bartl, Schottler, Hölling and Adaramola (2018), Invitation to Blind Test 5, Zenodo, [doi:10.5281/zenodo.1218555](https://doi.org/10.5281/zenodo.1218555): Table C.1, the blade of turbine T2, used in Blind Tests 1–4 | text layer of the PDF, typed and compared with an independent parse; provenance in `ntnu_bt_geometry.json` |
| `assets/references/s826_coordinates.csv` | NREL S826 coordinates | as above, Table B.1 (Somers 2005, NREL/SR-500-36344) | as above |
| `assets/references/ntnu_bt_geometry.json`, `bartl2018.json` | Provenance: sources, retrieval dates, hub, nacelle, tower and tunnel dimensions, notes | | |

The geometry files are copies of `paper2_literature/figures/rotor_performance/data/` (8 Dec 2026), as are the Bartl et al. files. Table 3 of the Blind Test 1 report (Krogstad and Lund) has the same chord and twist; the Blind Test 5 invitation states that its rotor is that of turbine T2, the rotor of Blind Tests 1–4. Bartl et al. measured on this rotor in the same NTNU tunnel. Their inflow A is the low-turbulence uniform inflow of Blind Test 1. The torque was measured on a separate rig with bearing friction subtracted, and no blockage correction was applied. The Blind Test 1 measurements themselves (Krogstad and Eriksen 2013, *Renew. Energy* 50, 325–333) are behind a paywall and only plotted. A later study quotes them as $C_P=0.45$, $C_T=0.9$ (arXiv:2406.09993, Sect. 3), consistent with Table 2 within the rounding.

No tabulated wake traverses of Blind Test 1 were found (the report's old address gives 404, the Wayback Machine has no copy, and Krogstad and Eriksen 2013 is behind a paywall). The measured wake at 6 D comes from the open data of Bartl et al. (2018), Zenodo [doi:10.5281/zenodo.1193656](https://doi.org/10.5281/zenodo.1193656) (CC-BY-NC-4.0), file `all_means.mat`, case `NTNU.NoGrid.D6.zero`: the same rotor at $\lambda=6$ in inflow A, a 17 × 21 two-component LDA grid at 90 mm spacing. `assets/references/bartl2018_wake_x6D_horizontal.csv` and `_vertical.csv` hold its lines through the rotor centre, with $k=(\overline{u'u'}+2\overline{v'v'})/2$ because the LDA has no third component; provenance in `bartl2018_wake.json`. `assets/plot_validation.py` also overlays Blind Test 1 profiles when they are added as `assets/references/bt1_wake_x<N>D_<line>.csv` (columns `r_over_R,velocity_deficit,tke`, $r$ signed along the line, deficit $1-u/U_\infty$, $k/U_\infty^2$). The measured bypass flow at 6 D runs at 1.03–1.13 $U_\mathrm{ref}$ from the tunnel blockage, which the unbounded particle domain does not have.

**Blockage.** The run is in free stream; the measurements are not corrected for the 12.8 % blockage of the closed tunnel. The tunnel walls cannot be modelled in this run: the particle solver has slip images in one direction only (the z slab of cases 04, 05 and 07), and a duct needs a second family of images with the diffusion, remeshing and FVM boundary velocities to match. `assets/blockage_correction.py` corrects the measured coefficients to free stream with Glauert's correction and with the closed-channel actuator disc of Barnsley and Wellicome (1990) in the form of Bahaj et al. (2007, *Renew. Energy* 32, 407–426). At $C_T=0.893$ they give $U_F/U_T=1.087$ and 1.053, so $C_P=0.364$–0.401 and $C_T=0.755$–0.805; `figures/validation_coefficients` shows the band of all three corrections beside the uncorrected values. The channel disc puts the bypass at 1.095 $U_T$, within the 1.03–1.13 $U_\mathrm{ref}$ measured at 6 D. Glauert's correction over-corrects as $C_T$ approaches 1. The actuator-line LES of Sarlak et al. (2016, *Renew. Energy* 93, 340–352) of this rotor between symmetry walls finds a much smaller effect: at $\lambda=6$, $C_P$ 0.54 and $C_T$ 0.83 at $B=0.2$ against 0.50 and 0.80 at $B=0.02$ (Figs 13 and 14, digitised to ±0.01). Interpolated to $B=0.128$ this scales the measurement to $C_P=0.447$ and $C_T=0.873$, the third estimate of the band. Their $B=0.2$ run misses the measurement by +0.07 in $C_P$ and −0.05 in $C_T$, so only the ratio is used. The band is therefore wide: $C_P$ 0.36–0.45 and $C_T$ 0.76–0.87. $C_T$ is the firmer comparison. The wake deficit of the measurement is plotted against its own bypass speed, the mean of $u$ beyond 1.5 R.

## Run

Run commands from this directory. `./allrun.sh` starts from $t=0$ and refuses to overwrite an earlier run; `./allcontinue.sh` resumes the latest accepted coupled backup; `./allclean.sh --case_name <name>` or `--all` deletes results.

| Command | What it does |
| --- | --- |
| `python setup.py --check` | Writes the STLs, checks that they are closed and that the layout is accepted, and prints clearances, Courant numbers and wall travel. Takes 15 s; no meshing. |
| `python setup.py --mesh-only` | Builds the mesh and stores it as `assets/coupled_rotor_mesh.npz` with its input hash; the run then finds it in the cache. |
| `python setup.py --pre-run` | Runs 10 coupling intervals into `solution/pre_run/` and `samples/pre_run/`, which `./allrun.sh` ignores. |
| `python setup.py --coarse N` | Coarsens every length by $2^N$ and thickens the blades by $2^N$, into `coarseN/`: a set-up check, not a flow. |
| `--end-time`, `--cores`, `--compute-device`, `--solenoidal-projection` | As named. |

### Cost

The FVM cost per cell and step comes from the pitching-airfoil run (case 07) of 5 Dec: 279,225 cells, 38 s per interval of 5 steps, 2.7e-5 s per cell per step with three PIMPLE passes and 8 ranks. The pessimistic figure comes from the 1 Dec test of the earlier rotor: 775k cells, 12 steps in about 600 s, 6.4e-5 s per cell per step, with 8 ranks on four physical cores and the particles on the CPU. Here a coupling interval holds two FVM steps, so the coupling overhead is shared by two steps only (case 07: five). The pre-run of 9 Dec (Verification) measured, at 5e-5 s and one step per interval with two PIMPLE passes: FVM 18–26 s per step, transfer 20–24 s per interval, particles 5–10 s, samplers about 3 s. 15 s of the transfer went to turning the velocity gradient of every cell into the rotor axes, one 3 × 3 product per cell; since OpenONDA commit `abc3715` it takes 0.5 s, and the transfer about 6 s per transfer.

| Item | Value |
| --- | --- |
| FVM cells | 3,811,795 with the nacelle and the tip-path ring to x = 0.672 m (11 Dec mesh; 940,992 background cells before refinement). The shorter box without nacelle and ring had 1,321,142 |
| FVM step; steps per revolution; total | 4e-5 s; 1,170; 33,750 (16,875 coupling intervals) |
| FVM time per step | 22 s measured with two PIMPLE passes and 8 ranks (pre-run, 18–26 s); about 33 s with three |
| Particles | about 3–4 M with the loaded wake to 7 D (240 k per metre of wake at a third of the full thrust in the spin-up test); the run stops cleanly at the 8 M limit (`state_limit_action="stop"`) |
| Time per interval besides the FVM | transfer about 6 s (20 s before the gradient fix), particles 7 s (170k particles; it grows with them), samplers 3 s: about 16 s |
| GPU memory | 2.6 GB in the pre-run (170k particles); the estimate for the 8 M capacity is about 11 GB (V100S 32 GB) |
| Wall time, two passes, Workstation | 15,625 intervals × (2 × 18–22 s FVM + 16 s) ≈ **9.4–10.9 days** (the FVM alone 6.5–8.0 days); 13.4 days before the gradient fix. More ranks (DelftBlue) shorten the FVM part |
| Meshing | With the nacelle: 34.6 GB of RAM, 64 min with 24 threads on DelftBlue (11 Dec); `assets/coupled_rotor_mesh.npz` is 193 MB. Three blades without it: 15.0 GB of RAM, 86.5 min with 8 threads on the Workstation (9 Dec); 82 MB. One blade alone: 5.5 GB, 35–55 min |

The pre-run measures the real rate: multiply its seconds per interval (the later intervals, without start-up) by 16,875. Run with two passes (`./allrun.sh --outer-correctors 2`). If that is still too long: `--end-time 1.05` (4.3 revolutions of statistics, and `end_time=1.05`, `window_periods=4` for S3 in `part2_analysis/analyse.py`).

### Output and disk

Forces, moment about the rotor centre and `rotational_power` of each blade are written every interval to `samples/blade_forces.csv` (one row per patch). The motion is written every 6 intervals. The wake is sampled from 0.9 s:

- traverses at x/D = 1, 3, 5 and 6 (horizontal, vertical, diagonal and antidiagonal, ±1 D at 4 mm) every 6 intervals, 98 per revolution;
- planes at the same stations (±0.7 m at 6 mm) every 25 intervals, 23 per revolution;
- streamwise lines at r/R = 1 and 0.5 to 6 D.

The particle invariants are written every 12 intervals. 720 FVM and particle frames are written every 6 intervals (3.7°) over the last 0.35 s, 1.004–1.35 s (7.4 revolutions, 12 s of video at 60 fps, 16 s at 45 fps), and a coupled backup every 0.024 s (300 intervals); the coupler keeps every backup.

The run takes about **140–160 GB**: FVM frames about 80 GB, particle frames about 40 GB, backups about 20 GB (52 of them), planes and lines about 7 GB. `solution/` and `samples/` therefore go to the 4 TB drive; the mesh (`assets/coupled_rotor_mesh.npz`, a few hundred MB) stays with the case.

### Workstation: mesh, pre-run and run

The run uses a frozen copy of the solver: a detached worktree, no branch. The case is copied to the run folder.

```bash
# 1. Frozen solver at the commit that holds this case
cd ~/Projects/OpenONDA && git fetch origin
hash=$(git rev-parse --short origin/development)
mkdir -p ~/openonda_work
git worktree add --detach ~/openonda_work/solver_$hash $hash

# 2. Run folder; big outputs on the 4 TB drive (the internal disk has about 60 GB free)
mkdir -p ~/openonda_runs/dynamic_cases
cp -r ~/openonda_work/solver_$hash/tutorials/coupled_fvm_vpm/06_rotor_flow ~/openonda_runs/dynamic_cases/
cd ~/openonda_runs/dynamic_cases/06_rotor_flow
mkdir -p /run/media/flavio/Backup-4TB/openonda_live/06_rotor_flow/{solution,samples}
ln -s /run/media/flavio/Backup-4TB/openonda_live/06_rotor_flow/solution solution
ln -s /run/media/flavio/Backup-4TB/openonda_live/06_rotor_flow/samples samples
export PYTHONPATH=~/openonda_work/solver_$hash

# 3. Check the layout (15 s), then mesh (hours; watch the RAM with free -g)
python setup.py --check
NUMBA_NUM_THREADS=8 nohup python setup.py --mesh-only > mesh.log 2>&1 &

# 4. Pre-run test: 10 intervals into solution/pre_run/. Note the seconds per interval in
#    solution/pre_run/coupler.log, the particle count, the largest Courant number in the FVM log
#    and the GPU memory (nvidia-smi --query-gpu=memory.used --format=csv -l 5 in a second terminal)
python setup.py --pre-run > pre_run.log 2>&1

# 5. The run (see Cost), with two outer passes
./allclean.sh --case_name pre_run
nohup ./allrun.sh --outer-correctors 2 > run.log 2>&1 &
```

**Spin-up checks (stop rules).** The rotor spins up over its first three revolutions (0.14 s).

- From t = 0.06 s: the lattice-scale energy $E(k_c)$ in the particle log and `vorticity_divergence_error` in `flow_integrals.csv` stay bounded; exponential growth stops the run (Solenoidal projection);
- the largest Courant number in `solution/coupler.log`: about 13 expected at full speed; well above 20, or still rising after the spin-up, stops the run;
- the coupler mismatch per face side: up to about 0.05 $U_\infty$ rms on the downstream face while the wake crosses it, 1–2e-3 on the others;
- at t = 0.19 s (backup `coupled_002400`): the induction factor at the disc $a \ge 0.2$, $C_T \ge 0.7$ and the power $\ge$ 110 W, steady or rising, towards the free-stream band $C_T$ 0.76–0.87, $C_P$ 0.36–0.45 (136–169 W); negative power or $C_T < 0.6$ and falling stops the run;
- the FVM log: no PIMPLE divergence, non-converged pressure or velocity warnings.

`./allcontinue.sh` resumes a stopped run from its latest backup with the same `PYTHONPATH`.

## Results

`./allplot.sh` writes the figures to `figures/`. The statistics come from the analysis of the run in `analysis/S3/`, written by [`part2_analysis/analyse.py`](../part2_analysis/analyse.py) over the whole revolutions 20–28, 0.936–1.311 s. The figures that need these statistics wait for them.

| File | Content |
| --- | --- |
| `figures/forces`, `blade_forces`, `phase_average`, `blade_azimuth`, `spectra` | Rotor and blade $C_T$ and $C_P$ against revolutions; phase averages over one revolution; blade loads against azimuth; spectra against the rotation frequency |
| `figures/wake_profiles` | Mean and rms of the axial and swirl velocity on the streamwise lines through the tip path and the mid blade |
| `figures/circulation_budget`, `coupling_diagnostics` | Net particle circulation with the strength the fringe removed; coupling residuals, near-wall circulation ratio and boundary mismatch per side of the turning box |
| `figures/validation_coefficients` | Revolution means of $C_P$ and $C_T$ after 0.95 s with their standard error, against Bartl et al. (2018) Table 2 |
| `figures/validation_wake` | Mean velocity deficit (measured: against the measured bypass speed) and $k/U_\infty^2$ on the horizontal and vertical traverses at x/D = 1, 3, 5 and 6, with the measured profiles of `assets/references/` (6 D now; 1, 3 and 5 D when the Blind Test 1 traverses are added) |
| `assets/rotor_flow.gif` | The last revolutions: FVM vorticity on the plane through the axis, particle vorticity outside the box, the blades |

The coefficients are $C_T=T/(\tfrac12\rho U_\infty^2\pi R^2)$ and $C_P=P/(\tfrac12\rho U_\infty^3\pi R^2)$, the definitions of Bartl et al. The power $P=\mathbf{M}\cdot\boldsymbol{\Omega}$ is the shaft power the fluid delivers, and $T$ is the thrust of the blades alone.

### Verification on 8 Dec (container, 15 GB RAM, no GPU)

- **Configuration.** `python setup.py --help` and `--check` run, and the coupler accepts the transfer layout (`validate_transfer_region`). The three STLs are closed and outward, 94.4 cm³ each. The blades lie 14.7 cells from the coupling faces, and the tip moves 3.0 mm per interval against the wall-guard limit of 3.0 mm, with a half thickness of 2 mm there.
- **Plots and analysis.** `assets/plot_validation.py` reads synthetic per-blade forces correctly; the plot scripts wait cleanly without data. `part2_analysis/checks.py` passes 3 of 3 with S3 redefined for this case.
- **Mesh of blade 0 alone at full resolution.** 652,265 cells, 11 GB, 636 s single-process. It passes the surface-topology check and the wall projection. It fails the last check: **6 fluid-cell centres lie inside the blade, 0.01–0.05 mm from its surface**. These are sliver cells:
  - three at the leading-edge apex, at r = 0.215 and 0.308 m;
  - three at the trailing edge of the root transition, at r = 0.054 m.

  That layout was replaced; see the Workstation entry below.
- **Not run here.** The coupled pre-run (no mesh) and the coarse checks: at $2h$ and $4h$ the blades are thinner than two cells, and their meshes fail the topology check even with the blades thickened.

### Verification on 8–9 Dec (Workstation, CPU only)

- **Mesh, single blades.** With the box layout, blades 1 and 2 alone failed the surface-topology check at the box faces (19 and 11 defects, 4 min, 3 GB each). With 0.75 mm over the whole blade, all three blades pass the topology check and the wall projection; the remaining centres inside the blade are those under Mesh.
- **Mesh, three blades.** 1,321,142 cells, 4.30 M faces, 15.0 GB, 86.5 min (`python setup.py --mesh-only`, 8 threads). Centres inside, accepted: blade 0: 8, deepest 49 µm; blade 1: 3, 106 µm; blade 2: 2, 48 µm. `--check` reports a tip Courant number of 3.3 in the blade cells at 4e-5 s.
- **Pre-run** (9 Dec, then 5e-5 s and one step per interval, `--outer-correctors 2`, 8 ranks, beside case 04 on the GPU). 10 intervals; the later ones took 46–59 s (FVM 18–26 s, transfer 20–24 s, particles 5–10 s). GPU 2.6 GB. Largest Courant number 12.5 at the impulsive start, 5.8 at interval 10, in the partial wall cells at the trailing-edge base corners (FVM step). Coupler velocity mismatch at interval 10: mean 5.7e-4, maximum 3.0e-3 $U_\infty$; rms by side 1.8e-4 to 1.25e-3. The rotor was still nearly at rest (spin-up), so its forces are not yet the operating point.
