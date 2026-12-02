# Wind turbine with meshed blades

The three-bladed turbine of the [VLM rotor tutorial](../../vpm/06_rotor_flow/README.md) with its blades fully meshed: the same planform, twist, radius, wind, tip-speed ratio, spin-up, time step, end time and wake sampling, so that power and blade forces compare blade for blade; only the blade model differs. The FVM resolves the blades inside a flat box, a disk normal to the rotor axis, which turns with the rotor; the vortex particles carry the wake in the inertial frame. The [reference flow](reference_flow/README.md) meshes the blades and the wake to two diameters downstream with the FVM alone.

| Quantity | Value |
| --- | --- |
| Rotor | $R=6$ m, hub radius 1 m, three blades 120° apart, no hub body |
| Blades | Chord lines of `assets/blade.json`, a copy of the VLM blade file `../../vpm/06_rotor_flow/assets/blade.json` (0.6 m at the root, 0.35 m at the tip, twist of the VLM design), with a NACA 0018 thickness cut to a flat base at 95 % of the chord; closed at root and tip |
| Wind; air | $U_\infty=7$ m/s along $+x$; $\rho=1.225$ kg/m³, $\nu=1.5\times10^{-5}$ m²/s |
| Rotation | $\lambda=\Omega R/U_\infty=7$, $\Omega=8.167$ rad/s about $-x$, sin² spin-up over one revolution |
| FVM disk | $[-3.8,4.8]\times[-10,10]\times[-10,10]$ m in the frame of the rotor |
| Cell and particle spacing | 0.2 m at the interface; 0.0125 m at the blades and 0.00625 m along their flat trailing-edge bases from 1.5 m radius |
| FVM step; coupling interval | 0.0005 s; 0.006 s (the VLM particle step) |
| End time; output | 15 s; fields every 0.018 s over the last 9 s (500 frames, about twelve revolutions), wake planes and lines every 0.018 s from 7.5 s, backups every 0.12 s |

## Physics and numerical model

The blade surfaces are generated at setup from the copied VLM blade file (`assets/blade_surface.py`): each of its 23 radial stations gives a chord line, the NACA 0018 thickness is laid off normal to it in the plane of the station, the section ends in a flat base at 95 % of the chord, and the sections are lofted and capped. The 18 % section keeps the blade tip more than two cells thick; with 12 % the 0.04 m tip collapsed cells in the mesher's wall projection. Three STL files, one per blade, become the wall patches `blade_0`, `blade_1` and `blade_2`.

The disk is a coupling box with all six faces on the particle interface, meshed as exact Cartesian planes, with the blades four octree levels finer and their trailing-edge bases five. Its faces follow the layout of the [cylinder calibration](../01_cylinder_shedding_flow/README.md): each lies at the side clearance plus the depth of the transfer layout from the nearest wall. The layout, an inset of 8.75 h and a blending ramp to 6 h, is 2.95 m deep at h = 0.2 m. The side clearance is 0.6 m, three cells (the wall band of the circulation budget) and 1.3 mean chords (the calibrated 1.3 D), and two root chords more downstream, as the cylinder's 2 D. Sideways the tip vortices sweep every azimuth of the turning disk at r = 6-6.5 m, so the side faces lie 10 m from the axis. The whole mesh turns with `fvm.RotatingMotion`, the rigid ALE form of [moving meshes](../../../docs/fvm.md#moving-meshes); the coupling geometry is kept in the turning body coordinates and the particles stay in the inertial frame ([moving bodies](../../../docs/coupling.md#moving-bodies)). The relative flow at the blade tips, about 50 m/s, sets the FVM step: with twelve substeps per coupling interval the tip Courant number is about 2 in the 0.0125 m blade cells, and the largest over all cells was 3.1-3.5 from the fifth interval of a ten-interval test on (8.4 in the first), with three outer PIMPLE passes. Both solvers use the equilibrium Smagorinsky closure, as the [cube](../02_cube_flow/README.md); the VLM rotor uses the Smagorinsky closure in its wake alone. The particle domain holds the disk at every angle, with an outflow fringe at its downstream end.

## Status

A run on 29 Nov with a disk of $[-2.4,2.4]\times[-9,9]\times[-9,9]$ m stopped at t = 0.522 s, when the FVM and particle velocities on the downstream face differed by 0.1 U_inf rms. That disk was thinner than the transfer layout: the blending weight reached one only 2.95 m inside each face, so no particle was ever replaced by FVM vorticity, and the circulation budget, a sum over the replacement region, checked nothing. The coupler now refuses such a layout when a case starts. The disk was then laid out as above; the blade walls and the 0.6 m band around them now lie where the blending weight is one. The flat trailing-edge bases, 7.4 mm wide at the tip and 12.7 mm at the root, are narrower than the 0.025 m blade cells first chosen, which left inverted wall-layer cells on them; the blades now take 0.0125 m cells and boxes of 0.00625 m cells follow each base from 1.5 m radius. Inboard the base is one blade cell wide, and boxes that cut the root cap leave the octree surface non-manifold.

A ten-interval test of this layout (1 Dec, 775,483 FVM cells) replaced the particles inside the disk at every interval: at the ninth the particle count went from 9,899 before the transfer to 129,350 after it. The rms velocity mismatch on the downstream face fell from 4.0e-4 to 2.5e-4 U_ref, where the 29 Nov run started at 2.4e-3 and grew. With eight FVM ranks on four physical cores and the particles on the CPU an interval took 598-626 s when no other run shared the cores, and up to 1,715 s when one did.

## Run

Run commands from this directory.

```bash
./allrun.sh
(cd reference_flow && ./allrun.sh)
```

`./allrun.sh` starts from $t=0$; `./allcontinue.sh` resumes the latest accepted coupled backup. `python setup.py --end-time 0.03 --compute-device cpu` runs a short check on the CPU; the particle solver otherwise takes the GPU. Meshing took 3.4 h (12,374 s) on eight CPUs in the 1 Dec test; the mesh is cached in `assets/`.

## Results

`./allplot.sh` writes PNG figures to `figures/`, the coupled rotor against the VLM rotor. The statistics come from the analysis of the run in `analysis/S3/`, written by [`part2_analysis/analyse.py`](../part2_analysis/analyse.py); the figures that need them wait for it. `--case-dir` and `--comparison-dir` read runs kept elsewhere.

| File | Content |
| --- | --- |
| `figures/forces` | Thrust and power coefficients of the rotor against revolutions, coupled against VLM, the statistics window shaded |
| `figures/blade_forces` | Thrust and power coefficients of each blade against revolutions |
| `figures/phase_average` | Rotor thrust and power over one revolution in 64 bins, with the cycle-to-cycle standard deviation as a band |
| `figures/blade_azimuth` | Thrust and power of each blade against its azimuth over the window, in the sense of rotation from the starting position of blade 0 |
| `figures/spectra` | Power spectral densities of rotor thrust and power over the window, against the rotation frequency |
| `figures/wake_profiles` | Mean and rms of the axial and swirl velocity on the streamwise lines at $r/R=0.25$ and 0.65 |
| `figures/circulation_budget` | Net circulation of the particle set (with the strength the outflow fringe removed), and with the FVM regions added, against its expected value, zero; and its residual over the total absolute strength of the particles |
| `figures/coupling_diagnostics` | Per coupling interval: residuals of the last coupling iteration against the tolerance, coupling iterations, near-wall circulation ratio of the vorticity transfer within its bounds, rms velocity mismatch at the FVM boundary per side of the turning disk with the maximum |
| `figures/validation` | Mean $C_T$ and $C_P$ of both rotors against the Betz limit and Glauert's optimum rotor at $\lambda=7$ without the hub annuli, theoretical bounds for infinitely many blades without drag; this rotor has no measurements |
| `assets/rotor_flow.gif` | The last two revolutions: FVM vorticity on the plane $z=0$ through the axis, particle vorticity outside the turning disk, the blades, with the thrust and power |
| `samples/blade_forces.csv` | Pressure, viscous and total force, moment about the rotor centre and `rotational_power`, `translational_power`, `power` of each blade patch every 0.006 s, as the VLM `vlm_surface_forces.csv` |
| `samples/flow_integrals.csv`, `samples/wake_*D.pvd`, `samples/streamwise_r*.csv` | Particle invariants, wake planes at 0, 1 and 2 diameters and streamwise lines at $r/R=0.25$ and 0.65, as the VLM case |
| `solution/fvm.pvd`, `solution/vpm.pvd` | Turning FVM fields and particle states |

`python -m assets.render_rotor_flow_animation presentation` writes `docs/assets/presentation/coupled_rotor_flow.mp4`, a 1920 × 1080 video of every saved state with the FVM cells and particles as vorticity discs, as the [presentation videos](../../../docs/visualization.md#presentation-videos) of the other cases.

The coefficients use $C_T=T/(\tfrac12\rho U_\infty^2\pi R^2)$ and $C_P=P/(\tfrac12\rho U_\infty^3\pi R^2)$ with $P=\mathbf{M}\cdot\boldsymbol{\Omega}$ the shaft power the fluid delivers, the definitions of the VLM case.
