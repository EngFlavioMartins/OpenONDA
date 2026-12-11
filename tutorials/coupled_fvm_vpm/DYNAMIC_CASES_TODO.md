# Dynamic-mesh cases 04–07: todo

*Case numbers in this file are those of its time. Since 11 Dec 2026: 04 oscillating cylinder, 05 tandem cylinders, 06 rotor, 07 pitching airfoil.*

Started 2 Dec 2026 on the XPS 17 laptop (RTX 3060 6 GB, 20 threads, 15 GB RAM).
Goal: verify the moving-mesh FVM and coupler, set cases 04 onwards up against published data
(or an FVM-only reference where no publication fits), run them, and put figures, forces, profiles
and videos in the Syncthing folder (`~/Projects/OpenONDA/tutorials`) for Paper 2
(`~/Nextcloud/Research/Hybrid_Solver_Paper2`).

## Starting state (read before doing anything)

- Worktree `.claude/worktrees/great-austin-a32ae6`, branch `dynamic-mesh-cases`, at `origin/development` 41b226c1.
- Main checkout (`~/Projects/OpenONDA`, development) is 72 commits behind origin and has 93 modified
  tracked files from Syncthing: 55 equal origin, 38 differ (`tutorials/.stversions/**`, which origin no
  longer tracks, and `tutorials/vpm/03_vortex_interactions/**`, which origin split into 03 + 08).
- Upstream already has (Workstation commits up to 29 Nov):
  - Task A (several FVM domains) and Task B (rotor blade mesher) done, acceptance tests passed (`PART2_RUN_REPORT.md`).
  - Restart of moving-frame runs fixed in 1b1bc56f; vorticity-transfer weak-strength fault fixed in e6a2692c.
  - All coupled runs from 82eaf968 are superseded by e6a2692c and must run again; the FVM-only references
    S1 (05), S2 B1/B2 (04), S4a (07) stand (FVM code unchanged), but live on the Workstation's 4 TB drive.
  - Published laminar points wired in as options: 04 Dorogi & Baranyi (2018) Re 150; 05 Zaman et al. (2012)
    Re 500, k = 4 and 6; 07 tandem at Re 100. `published_values.csv`, `plot_validation.py`, `allplot.sh`
    and render scripts exist for 04–07.
- The local `tests/` folder here is empty (the test repository lives on the Workstation).

## Decisions (user, 2 Dec 2026)

- Everything runs on this laptop.
- Published data are the main comparison; an FVM-only `reference_flow/` only where no publication fits.
  B1/B2 of Martins & Avila (Re 6400/8300) are dropped.
- Renumber: tandem cylinders 07 → **06**, rotor 06 → **07**. The rotor waits; everything else must be done properly.
- Cases 04, 05 and 06 become **3D** (spanwise-periodic span, turbulent Re), resolved well enough to show
  streamwise/hairpin vortices as in the cube case, with the **spectral-cusp LES** (3df58b35) for the particles.
  Watch the numerics: resolution, turbulence statistics, LES activity, budgets.
- **3D cost corrected (2 Dec)**: cube timings (130k FVM cells, 8 cores: 120–320 s per 0.1 s interval)
  scale to 1–2 weeks per 3D coupled run at Re ~1000. User chose: all three 3D at the LOWEST Re with
  published 3D data, trimmed (h ≈ 0.06, short spans, ~12 periods of statistics), ~3 weeks total.
- Main checkout synced to origin/development 41b226c1 on 2 Dec (reset --mixed + checkout of code paths;
  tutorials already mirrored the Workstation via Syncthing). Backup of the 93 local entries in
  `~/openonda_runs/dynamic_cases/premerge_backup/`.

## 1. Verify the moving-mesh solvers

Each check is a short scripted run with a pass limit stated before it runs. Script and output go to
`~/openonda_runs/dynamic_cases/verification/`.

- [x] FVM rotating mesh (GCL + rotation): cylinder spinning up in still fluid on a mesh turning about its axis vs exact radial diffusion: u_θ within 1.4 % of ΩR (cut-cell discretisation), far field at rest to 3.6e-5 ΩR. (A body-free box cannot be meshed: the mesher needs a surface.)
- [x] FVM Galilean check (freestream far field): translation along x and y, forces equal to 2e-4 of the drag (solver tolerance). Also with the coupler's mixed outer boundary, with set_initial_velocity, and with coupling-iteration capture/restore: all 1e-5.
- [~] FVM static-rotation check: not run; rotation covered by the spin check and the earlier S1 planar comparison (coupled vs FVM-only pitching, Cd −1.3 %, C_L1 +2.0 %)
- [x] FVM ElasticMount free decay (ρ = 1e-8): displacement equals the analytic damped oscillator to 3.5e-10 m (displacement counted from the start pose)
- [x] Restart: coupled elastic run continued from its 2 s backup = uninterrupted to 7e-8 N (2.5e-7 of the peak) and 3e-10 m
- [x] Coupler Galilean check: planar cylinder, fixed vs box translating at −0.5 m/s in a 0.5 m/s stream: forces equal to 1.8e-4 of the drag. (A first attempt differed by 12 %: my driver halved ν with the stream; not a solver fault.)
- [~] Coupler rotating check: covered by the S1 planar comparison at 82eaf968 (before the transfer fix) and the C090 restart run; budgets of the 3D run to be read from its diagnostics
- [x] Coupler restart of a heave+pitch run (CompositeMotion, C090 motion, planar coarse): continued from 1.0 s = uninterrupted, forces to 3e-8 (3e-7 relative), motion exact
- [~] Two domains in relative motion: acceptance tests of Task A passed on the Workstation; the 3D S4b run will be read from its per-domain diagnostics
- [x] Faults fixed and committed on branch dynamic-mesh-cases: b35eefc5 (spectral cusp units, slab, walls), afcf85c7 (ElasticMount added_mass). No tests/ folder on this laptop: checks are scripts in ~/openonda_runs/dynamic_cases/verification/

Found while setting up the 3D runs:
- [x] **Added-mass instability** of the staggered ElasticMount force at m* = 2: drag −236 N then −511 N in two intervals (3D);
  planar coarse m* = 2: velocity 0.6 U after 8 steps. Fixed: ElasticMount(added_mass=m_e) integrates
  (m+m_e)x'' + bx' + kx = F + m_e a_n (afcf85c7); planar check stable and smooth with m_e = ρπD²L/4.
- [x] Case 04 impulsive start kicks the light cylinder (m* = 2) to ~U/m* in one step; the transfer CFL check
  stopped the pre-run (1.67 L_remesh per interval). Fixed in the case: quintic `VelocityRamp` from rest over 6 s.
- [x] Mesher stall: a slab of ±6 wall cells stalls in mesh optimisation; slabs of ±6 interface cells mesh in ~2 min.
- [x] Long cylinder STL (±0.6 m) shorter than the 2 m spans: wall not conformal; stretched to ±1.5 m in cases 04, 06.

## 1b. Spectral-cusp LES: needed before the 3D cases

Found 2 Dec while reading `openonda/vpm/turbulence/spectral_cusp.py` (3df58b35):

- [x] **Units fault** (fixed 2 Dec; check: ν_t ratio 1.0009 for one vs two blobs): `E(k_c)` is the total kinetic energy of the transform box per unit wavenumber
  (m⁶/s², logged as such), not the spectrum per unit volume (m³/s²) that the Chollet–Lesieur formula
  needs. `ν_t` then has units m^3.5/s and scales with sqrt(volume of the vortical region). Fix: normalise
  by the volume the estimate averages over (vortical support), document, test with a homogeneous field
  of known spectrum. Case 08 (interacting rings) used the old scaling: tell the user; rerun only if asked.
- [x] **Slip slab** (done; matches 9 explicit image periods to 1.5e-4 of max|ω|): refused (`config/case.py:159`, `gbd.py:451`). Extend: build one z period
  (2 × span) from the slab nodes with axial parity (ω_x, ω_y odd, ω_z even), transform with no z padding,
  damp, write the physical nodes back. Test: result equals the unbounded closure applied to the
  explicitly mirrored field.
- [x] **Walls (every coupled run)** (done; solid nodes exactly zero; wall sheet in excluded box leaves ν_t unchanged, 290× without exclusion): refused when `lattice.wall.active`. Keep solid nodes at zero after
  damping and leave the FVM replacement region out of the E(k_c) estimate (it is rebuilt from the FVM
  every interval, and its wall sheets would set ν_t for the whole wake).
- [ ] FVM side stays equilibrium Smagorinsky (as the cube); span faces of a multi-layer slab must be
  `slip` (to match the particle slip planes), not `cyclic`.

## 2. Case set-up against published 3D data

- [x] Literature search (agent report 2 Dec):
  - 04: Verma & De 2022 (Phys. Fluids 34 103616, arXiv 2211.03307): Re 1000, m* 2.546, ζ 0, span 9.6D free-slip ends; A_y* from Fig. 11; Table II at m* 2, U_r 6: C_L,rms 0.151, A_y* 0.653 (3D? to confirm). Gsell et al. 2016 (Re 3900, Lz 3D periodic, Table 1 at U* 6) too costly here.
  - 05: no periodic-span 3D pure-pitch study with tables at Re < 1e4 found yet; follow-up asked (Deng et al. 2015, Moriche et al.).
  - 06: Papaioannou et al. 2006 JFM 558: 3D DNS Re 500/1000, Lz 3π periodic; Re 1000 P/D 5: St 0.186, C_D1 0.95, C_D2 0.58 (digitised ±0.005/±0.03); no rms lift.
- [x] Chosen points (agent follow-up 2 Dec):
  - **04**: Verma & De 2022 Table II (3D, span 9.6D free-slip ends, grid 3 bold): Re 1000, **m* = 2**, ζ = 0,
    f_x = f_y, **U_r = 6** (f_n of the springs, vacuum by inference): **C_L,rms 0.151, A_y* 0.653**, A* = (max+|min|)/2.
    Context: Fig. 11 (m* 2.546, dig.) A_y* ≈ 0.62 at U_r 6; Fig. 22 (m* 2.546, U_r 6, Re 800): A_x* 0.062, C_D 1.59, f_x/f_n 2.045, f_y/f_n 1.022.
    Statistics after tU/D = 300 in the paper.
  - **05**: Moriche, Flores & García-Villalba 2017 JFM 828 (arXiv 1707.07440) Table 1, NACA 0012 heave+pitch, Re 1000,
    h = c cos(2πft), θ = θ_m + 30° cos(2πft + φ), pivot c/4, k = 2πfc/U = 1.41. 2D database; their 2016 IJHFF paper
    says 2D and 3D forces agree (lift-dominant case, likely C090). Run **C090** (θ_m 20°, φ 90°, period 2T):
    c_t −0.1419, c_t' 0.9511, c_l 2.7850, c_l' 2.9327, η 0.
  - **06**: Papaioannou et al. 2006 Table 2 (3D, Lz 3π periodic, Nz 64): **Re 500, P/D 5: C_D1 1.082, C_D2 0.552, St 0.192**;
    single cylinder Re 500: C_D 1.154, St 0.206.
- [ ] Old candidate list:
  - 04 cylinder with 2 DOF (candidates: Verma & De 2022 3D DNS Re 1000 m* 2.546; Jauvtis & Williamson 2004 experiment m* 2.6; Zhao et al.)
  - 05 pitching airfoil (candidates: Zurman-Nasution, Ganapathisubramani & Weymouth 2020 JFM 886 A25, 2D vs 3D pitching at Re 5300; Visbal; Moriche et al.)
  - 06 tandem cylinders (candidates: Papaioannou et al. 2006 JFM 558; Carmo et al. 2010 JFM 644; Xu & Zhou 2004 Exp Fluids St vs L/D; Kitagawa & Ohta 2008 LES)
- [ ] Choose Re, geometry, span and motion of each case to match one publication; record the values in `assets/published_values.csv`
- [x] Renumber 06 ↔ 07 (folders, docs links, part2_analysis, coupled README) — case READMEs, run report and paper notes still to update
- [x] 3D set-up of 04, 05, 06 (setup.py written; extruded section, slip span, Smagorinsky FVM, spectral-cusp VPM, spanwise-modulated start-up vortex) — sizes to confirm with pre-runs
- [x] reference_flow/ removed from 04, 05, 06 (published data instead); published_values.csv rewritten
- [x] Rotor (07) no longer waits (8 Dec): case chosen and set up. NTNU Blind Test model turbine (D = 0.894 m, three S826 blades,
  geometry of BT5 invitation Table C.1 = BT1 Table 3) at U = 10 m/s, λ = 6; reference C_P 0.468, C_T 0.893 (Bartl et al. 2018
  WES 3:329, Table 2, inflow A); wake traverses at 1, 3, 5 D (horizontal and diagonal). One square FVM box turning with all three
  blades (three blade boxes need root cuts of 28-45 % of R and a solver change for the blade azimuths; README), no hub/nacelle,
  h = 12 mm, blade cells 1.5 mm, leading/trailing-edge boxes 0.75 mm, coupling interval = FVM step 5e-5 s, end 0.9 s
  (19.2 rev, 18,000 intervals), statistics 0.65-0.9 s (5.3 rev). Blade 0 alone meshes to 652k cells (three blades ~1.18 M).
  reference_flow/ and the VLM comparison removed.
- [ ] Rotor (07) before 12 Dec on the Workstation (commands in its README):
  - [ ] mesh: the one-blade mesh still fails the last check (6 sliver cells, centres 0.01-0.05 mm inside the blade at the
    leading-edge apex r = 0.21/0.31 m and the root transition r = 0.054 m); `setup.py --mesh-only` prints the places;
    three blades need ~25-35 GB RAM
  - [ ] pre-run (`setup.py --pre-run`, 10 intervals): s/interval, particles, GPU. Estimate 32 s/step with 3 PIMPLE passes
    = ~7 days (over budget), ~5 days with `--outer-correctors 2`: decide on the pre-run (README, cost)
  - [ ] start the run; ~130-150 GB on the 4 TB drive
- [ ] Output in every run: forces every coupling interval (≥ 100 per period, FFT-ready), motion, wake lines, backups, 500 field frames over the last periods (≥ 300 frames for 10 s at 30 fps), transfer diagnostics; all intervals whole multiples of the coupling interval
- [ ] Run length: transient + ≥ 10 periods of steady state for statistics
- [x] **2 Dec chain lost to GPU OOM**: 04 died at t = 17.2 s, 05 at 2.4 s, 06 at 6.9 s, all in the spectral-cusp cuFFT plan, while the 05 planar test and the interface-placement queue.sh runs shared the 6 GB GPU. Fix e87d11d7: a cusp step without device memory is redone on the host (identical result). Chain restarted 4 Dec: waits until no interface_placement job runs, then 04 (continued from t = 16 s), 05, 06, 06 heaving from scratch, one GPU job at a time
- [x] 05 planar test (C090, Moriche Table 1, 2 double periods): c_l mean 2.763 vs 2.785 (−0.8 %), c_l rms 2.956 vs 2.933 (+0.8 %), c_t rms 0.918 vs 0.951 (−3.5 %), c_t mean −0.208 vs −0.142 (0.066 more drag)
- [x] **Boxes re-sized to the interface-placement rule (5 Dec)**: replacement region ends past 1.14 L_r (aim 2.2–2.4), side faces at wake |u'|rms ≤ 0.2 U measured at points fixed in the moving box, worst face over a cycle (docs/coupling.md, study ~/openonda_runs/tests/interface_placement/STUDY.md). 04 (±2 D) stopped at t = 20.15 s with BoundaryMismatchError (y− side rms 0.103 > 0.1; |u'| 0.45 U on the y− face in the box frame, wake turned to y−) → ±3 D. 05 planar: 1.2 U on y−, 0.43 U on y+ of the ±1.4 box (Biot–Savart from the particles, matches the FVM to 0.01) → (−1.6, 2.0, −3.2, 3.6), faces 0.18/0.19 U; 05 3D stopped at t = 6.4 s. 06: upstream box to 3.2 D (replacement region to 2.02 D, holds for L_r ≤ 1.77 D: measure L_r on the run), downstream box (−1.6, 3.6) D. Fringes two wake wavelengths (04 12 m, 05 9 m, 06 10 m), wider particle domains, wider wake lines; 05 to 12 periods
- [ ] Check on each new run, in its first periods: per-side mismatch (coupler.log), box-frame |u'| on the side faces from the wake lines, L_r of 04 and 06
  - 05 (5 Dec, t = 0.85 s): 279,225 cells, 38 s per coupling interval (about 38 h to 12 periods), per-side mismatch below 5e-4 U; 04 and 06 cell counts still to enter in their READMEs when they mesh
- [x] **Divergence blow-ups (6 Dec)**: 05 stopped at t = 10.8 s and 04 at 24.75 s on the Lagrangian CFL check, at a stationary grid-scale hot spot in the particle layers next to the slip planes (04: x = 7.4 D; 05: z = 0.48), where the vorticity divergence grew first (edge layers 0.16–0.44 against 0.07–0.18 inside). Not the LES: the cusp eddy viscosity stayed below 0.1 ν globally and 0.5 ν locally while the spot grew; the slab image velocity checked against a brute-force image sum to 0.003 U at the planes. Fix 638aa24c: GBD solenoidal projection between slip planes, on in 04–06; all three rerun from t = 0 on solver_4b33c0c68. Samples of the runs without it in ~/openonda_runs/tests/slab_projection/without_projection
- [x] **05 box back to the planar-test sides (6 Dec)**: the 0.2 U side rule measured at points fixed in the moving box asked for y = −3.2..3.6 (279,225 cells), but the planar test on ±1.4 kept the side mismatch at 0.014 U over 8 periods with lift within 0.8 %. Box (−1.6, 2.0, −1.4, 1.4), 99,225 cells; particle domain (−3, 19, −7, 5); docs/coupling.md now sizes moving boxes by the mismatch of a planar coupled run. 04 keeps ±3 D: at ±2 D it did stop on the mismatch check
- [x] **05 cut to 8 periods (6 Dec)**: the interval cost grows with the particles (11 s at the start, 100 s at 650k in the earlier run), so 12 periods would take 4–6 days. 8 periods: 4 of start-up, statistics over the last 4 (two flow cycles, twice Moriche's 2T); fields every 8 intervals keep 300 frames (10 s at 30 fps). Expected: 05 ~Wed 9 Dec, 04 ~Fri 11, 06 fixed ~Sat 12, 06 heaving ~Sun 13 Dec
- [x] Moving walls as ParaView surfaces (ddcc1db1): a moving FVM mesh writes its wall patches with every frame, `solution/walls.pvd` (`walls/walls_<step>.vtp`, ~130 kB each for the 04 cylinder); 05 and 06 heaving pick it up. 04 runs on the older code: its walls are written from `samples/motion_history.csv` (mesh `cylinder` patch + mount displacement; matches the FVM frame exactly) by a backfill loop until the run ends

## 2b. Still to do for the set-up

- [ ] Case READMEs 04, 05, 06 (after pre-runs: cells, cost); docs/tutorials.md rows; coupled README
- [ ] Plot scripts (plot_results, plot_validation, render_*) for literature-only comparisons and 3D fields (Q-criterion renders)
- [ ] part2_analysis run definitions for the new runs (no comparison run; published values)
- [ ] 06 heaving run (S4b): heave at the measured downstream shedding frequency, after the fixed run

## 3. Meshes and runs

- [x] Meshes built and cached in the stage folders: 04 255,952 cells (34 layers), 05 180,625 (25 layers), 06 106,964 + 109,720 (26 layers)
- [x] 04 pre-run 2.4 s: exit 0, 28 s per 0.05 s interval, 1 coupling iteration, mismatch ≤ 1e-3 U, wall ratio 1.0002, peak GPU 2.1 GB, 7.5 GB RAM → ~20–40 h. 06 smoke 10 intervals: ~10 s per interval → ~7–20 h. 05 smoke: stopped on the particle wall guard at T/100 (trailing edge 0.025 m per interval) → T/300 (d96c0ac8), rerun
- [ ] Production queue `~/openonda_runs/dynamic_cases/campaign/production.sh` (log `queue.log`): 04 → 05 → 06 fixed → 06 heaving at the measured downstream shedding frequency; solver export solver_afcf85c7 = commit d5ab6287 (tree c9535f27); records in stage/<case>/records/<label>/
- [ ] Copy samples, metadata and figures to the Syncthing folder (`~/Projects/OpenONDA/tutorials`); raw `solution/` stays out of Syncthing per `.stignore`

- [x] Spectral cusp switches on once the wake leaves the FVM box: case 04 E(k_c) 0 to t = 4 s, then 1e-9 m³/s², ν_t(k_c) ≈ 3e-6 m²/s (0.3 % of ν) at t = 6–12 s, sink ~2e-4 m⁵/s³. Keep watching as the 3D wake develops.

## 4. Post-processing

- [ ] `part2_analysis/analyse.py` for every run (statistics, phase averages, spectra, budgets)
- [ ] `allplot.sh` of each case: contours, forces, spectra, wake profiles, validation figures
- [ ] Videos: 1920×1080, 30 fps, ≥ 10 s, from the saved states
- [ ] Update `PART2_RUN_REPORT.md` and the case READMEs with the numbers
- [ ] Commit on development (no attribution lines, user's style); push only after the user agrees

## Notes

- Commit style: short imperative sentences, no Claude attribution (memory: commit-to-development).
- Fixed output cadence: never tie output intervals to the substep count (memory: fixed-output-cadence).
- Studies go in existing cases, never in new case folders.
