# DelftBlue run plan, 11 Dec 2026

Checked on DelftBlue at 14:46 CET on 11 Dec 2026 (squeue, coupler/vpm logs, particle files). The
maintenance reservation `MaintenanceWeekend_2026-12` runs from Sat 12 Dec 00:00 to Mon 14 Dec 09:00
CET. Limits for `innovation`: 4 running jobs, 24 h per job. Every chain resumes by itself on Monday
from its latest backup (afterany links, `--time-min` lets tonight's links shrink to end before
00:00).

## 0. State at 21:30 CET, 11 Dec (supersedes the sections below where they differ)

Cases are renumbered (f1f0c513d): 04 oscillating cylinder, 05 tandem cylinders (was 06), 06 rotor
(was 07), 07 pitching airfoil (was 05, not in Paper 2). On DelftBlue the folders are
`coupled_fvm_vpm/{04_oscillating_cylinder,05_tandem_cylinders,06_rotor_flow}`; links at the old
paths stay until the old chains have ended.

| Run | Chain (jobs) | Solver | Setup | Resumes |
|---|---|---|---|---|
| 04 | oo04 1833006–014, A100, held for the band test | e18af66c | band blending 0.3, otherwise pre-trim physics (floor 0.01 1/s, domain x 22, fringe 12), END 16 periods, fields from t = 48 s, backups every 1 s | after the band test passes, from coupled_000560 (t = 28 s) |
| 05 | oo05 1821132, 1832621–627 | e18af66c | trim (floor 0.05, domain x 20, fringe 5), END 88.32 s, fields from 36.48 s | after maintenance from its latest backup |
| 06 rotor | oo06rot 1832571–583, A100 | b5d6aff (nacelle) | `--outer-correctors 2 --cores 24`, END 1.35 s, 720 frames, from t = 0 | started 20:05, then Mon 09:00 |
| 03 render | oo03r 1820832–834 | 33c92f4d | unchanged | Mon 09:00 |

**04 trim failure.** The trimmed restart at t = 28 s ran to t = 30.05 s and stopped on a
BoundaryMismatchError: the largest outer-boundary velocity mismatch climbed every interval from
0.30 to 1.06 U (pre-trim it stayed at 0.22–0.38 U). The trimmed backups are kept in
`solution/span_9.6D/trimmed_failed_1211/`, the trimmed setup as `setup.py.trim_failed_1211`. Test
oo04T1 (tests/04_mismatch_e18af66c, pre-trim physics on e18af66c from the same backup) climbs the
same way, 0.25 to 0.53 U in its first intervals, so the trim did not cause the stop. In the older
221fa964 links the largest mismatch was already growing, 0.17 to 0.37 U from t = 20 to 28 s.
Likely cause: the band between the transfer surface and the outer FVM boundary is left to the
particles (`band_blending_weight` 0; case 02 uses 0.3). Monday 09:00, oo04band (1833005,
tests/04_band_test, 5 h) runs 04 from t = 28 s with 0.3. Then oo04gate (1833015) reads its log: at
least 20 intervals, the last 15 below 0.30 U and no stop, and it installs
`setup_production_band.py` in the 04 folder and releases the chain; otherwise the chain stays held.
The trim stays out of 04 until it is tested together with the blending. 

*Update, 12 Dec 21:00:* the laptop slice test stops on the same face with blending 0.3 (t = 30.05 s)
as with 0 (t = 30.15 s), so 0.3 is not a fix. oo04band and oo04gate are to be cancelled when
DelftBlue returns, and the 04 chain stays held until a setting passes. Tests run on the laptop or
the workstation, not on DelftBlue.

With ~3.5 M particles 04 ends about Mon 21 Dec.

**05 watch.** After the trim its largest mismatch went from 0.03–0.14 to 0.16–0.22 U, then back to
0.14 U. Hold rule: above 0.5 U, or rising for 10 intervals in a row, revert to the pre-trim setup
and backup coupled_000440.

**Rotor mesh.** c74273a, 5e4762f and 94929fd failed the cfMesh surface-topology check at the blade
root and nacelle junction (logs in `tests/_logs_2026-12/06_rotor_mesh_attempts/`). b5d6aff (1.5 mm
nacelle cells, 6 mm root gap) passed: 1 h, 34.6 GB, centres inside a blade at most 106 um (tolerance
112 um). Stop rules: more than 120 k particles per 0.01 s after the spin-up, more than 4.5 M before
the wake reaches 7 D (expected 3–4 M plus ~10 % for the nacelle wake), divergence error above 0.02,
E(k_c) doubling in under 5 ms, or the |alpha| < 3 threshold fraction 10 points above the smoke-test
baseline.

**Cleanup.** `openonda_runs` went from 211 GB to 130 GB and 17 old solver copies were removed; the
text records of every deleted run are in `tests/_logs_2026-12/` with `CLEANUP.log`.

## 1. What runs, and where it stands now

| Case | Job chain | Now | Particles | Wall per interval | Solver |
|---|---|---|---|---|---|
| 04 VIV cylinder, span 9.6 D | 1729857 running (ends ~17:07 today), then 1821129, 1821130 | t = 27.55 of 120 s | 3.35 M, +0.15 M per s | 390–480 s (A100) | 221fa964 → e18af66c at 1821129 |
| 06 tandem, span 9.42 D, fixed | 1729860 running (ends ~18:04), then 1821131, 1821132 | t = 20.1 of 110.4 s | 3.26 M, +0.15 M per s | 390–500 s (V100S, 48 cores) | 221fa964 → e18af66c at 1821131 |
| 07 rotor production | 1821399–406 (8 links), starts when lag test 1820826 ends ~15:35 | not started (t = 0) | target 0.17–0.25 M early | ~37 s (lag test, 0.34 M) | e18af66c |
| 03 wing render 0–96 s | 1820831 running (9 h), 1820832–34 | t = 0.32 of 96 s | 0.52 M, cap 3 M | ~150 s early (A100, 8 cores) | 33c92f4d (frozen, same as laptop) |
| Rotor lag tests | 1820826 running (1:10), 1820927 held | — | — | — | — |

**Why 04 and 06 are too slow.** As configured they need ~1,850 more intervals each at ≥ 450 s:
about 10 days of GPU time each, past 21 Dec. Three things cost the time:

1. **The particle count keeps growing** as the wake fills the 26–29 D long particle domain, and
   much of it carries almost nothing. Measured on the latest particle files (04 at t = 27.5,
   06 at t = 20.1):
   - 23 % (04) and 16 % (06) of particles hold 0.2 % of the total strength (|α| < 3× the
     regeneration threshold 0.01·h³); 37 % / 33 % hold 1.0 % / 1.4 %.
   - 44 % (04) of particles sit past x = 9.4 D, inside the 12 D outflow fringe, which damps them
     anyway. They hold 25 % of the strength but are 10–22 D behind the body.
2. **"State checks and samplers" take 35–45 % of each interval** (150–260 s of 390–480 s): a
   full velocity-and-gradient evaluation of all particles every interval, plus a 125 MB particle
   frame and a 24-rank FVM frame every 0.1 s.
3. **The end times ask for 20 natural periods (04) and 21 shedding periods (06).** The 04 response
   settles in about 8 periods; 6 more periods are enough for A_y* and C_L rms. 06 needs about 7
   periods for the downstream cylinder to settle, then 8 for C_D and St.

FVM is only 7–10 % of the interval in both cases; adding cores would not help.

## 2. The exact setup of each run

Particle spacing and FVM mesh stay as they are in all four runs. Changing h would need a new mesh
and a restart from t = 0, which wastes the 45 h already invested in 04 and 06. h = 0.06 D is
adequate: about 17 particles across the near wake's shear layers at 1 D downstream, and the FVM
resolves the boundary layer (below).

### 04 oscillating cylinder (Paper 2, Verma & De 2022)
- Re 1000, U_r 6, m* 2, ζ 0, span 9.6 D between free-slip planes (your 1:1 span rule).
- FVM: 908k cells, interface cells 0.06 D, wall cells 0.015 D (first cell centre y+ ≈ 1.2 at
  C_f ≈ 0.05; about 7 cells across the separating layer), dt 0.005 s, 10 substeps, coupling
  interval 0.05 s, 3 outer correctors, 24 ranks.
- VPM: h = 0.06 D, Gaussian core ratio 1.05, GBD with solenoidal projection, spectral eddy viscosity.
- **Changes from the next link (1821129, ~17:07 today), on e18af66c:**
  - End time 20 → **14 natural periods (84 s)**. Statistics over periods 8–14 (t = 48–84 s).
  - Vorticity floor 0.01 → **0.05 U/D**: removes an estimated 25–30 % of particles holding
    0.5–0.7 % of the strength. Still 100× below the wake's median core vorticity at 2–4 D.
  - Particle domain x_max 22 → **16 D**, fringe 12 → **6 D**: the fringe still starts at 10 D, so
    nothing in the first 10 D changes.
  - Field frames 0.1 → **0.2 s** (30 frames per period, enough for a smooth animation).
  - All of this lands at t ≈ 28 s, before the statistics window, so every statistic comes from one
    configuration.
- Expected: ~2.3 M particles, ~250–300 s per interval.
- **Finish: Thu 17 Dec** (~86 h of run from Mon 09:00). Without the trims: Sat 19 Dec.

### 06 tandem cylinders, fixed (Paper 2, Papaioannou et al. 2006)
- Re 500, L/D 5, span 9.42 D between free-slip planes.
- FVM: two domains, interface cells 0.06 D, wall 0.015 D, dt 0.006 s, 8 substeps, coupling
  interval 0.048 s, 48 ranks (kept: the 24-rank start failed on 10 Dec).
- VPM: h = 0.06 D, the same operators as 04.
- **Changes from the next link (1821131, ~18:04 today), on e18af66c:**
  - End time 110.4 → **78 s (15 periods of 5.2 s)**. Statistics over the last 8 (t = 36.4–78 s).
  - Vorticity floor → **0.05 U/D**; domain x_max 25 → **20 D**, fringe 10 → **5 D** (fringe start
    unchanged at 15 D, 10 D behind the downstream cylinder); frames 0.096 → **0.192 s**.
- Expected: ~2.3 M particles, ~250–300 s per interval.
- **Finish: Thu 17 Dec** (~93 h of run from Mon 09:00). Without the trims: Sat 19 Dec.
- The heaving variant does not fit before 21 Dec in the 4-job limit. It can start once 03
  finishes (Wed 16 Dec), if you still want it, and would end around 24 Dec.

### 07 rotor production (Paper 2, Bartl & Sætran)
- The rotor thread's settings as committed on e18af66c: TSR 6, U 10 m/s, D 0.894 m; FVM 1.77 M cells
  with the 6 mm tip-vortex ring, 0.75 mm blade cells, WALE, dt 4e-5 s, 2 substeps (interval
  8e-5 s), 2 outer correctors, 24 ranks, gpu-a100; VPM h = 12 mm, floor 0.1 1/s, projection with
  the halo fix; spin-up over 3 revolutions.
- **End time: 1.15 s** (with the 7.5 D particle domain) is the only length that fits. About 14,400
  intervals at ~40 s is ~150 h. Starting at ~15:35 today: **finish Sun 20 Dec**. 1.35 s would end
  around Mon 21 Dec in the evening. This is the choice that's still waiting on you.

### 03 wing render 0–96 s (thesis animation)
- Unchanged from the laptop run: frozen 33c92f4d, fields every 0.08 s from t = 0, 8 ranks, A100.
  The A100 has 80 GB, so the laptop's out-of-memory stop at 1.9 M particles (t ≈ 9 s) cannot recur.
- ~1,200 intervals at ~150–250 s: **finish Wed 16 Dec**. The four links give 81 h. I add a fifth
  as a reserve.
- 1,200 frames will take about 300–400 GB. They stay on /scratch, and the frames are rendered on
  DelftBlue (pvbatch on a CPU node), so only the PNGs and samples travel to the laptop.

### Paper 1 placement runs
None needed. The closing queue finished on 10 Dec, 13 of 14 runs. YS0 (lateral faces at 1.2 D)
stopped at t = 0.04 s with a 0.104 U boundary mismatch on the y- side. That is a result: the box
is too narrow, which matches the 0.2 U lateral rule. It doesn't need a rerun.

### Showcase (fish school or V formation)
It can't run before 21 Dec without delaying a paper case. The first free slot is Wed 16 Dec,
when 03 ends. I'd schedule it after 21 Dec unless you pick it today and accept a short run.

## 3. Timeline

```
Fri 11 Dec  14:23  03 render link 1 (to 23:20)
            15:35  07 rotor link 1 (to 23:40) after the lag test
            17:07  04 link on e18af66c + trims (to 23:40)   <- restart check 17:20
            18:04  06 link on e18af66c + trims (to 23:40)   <- restart check 18:20
Sat 00:00 – Mon 09:00  maintenance (nothing runs)
Mon 14 Dec  09:00  all four chains resume from their latest backups
Wed 16 Dec         03 render ends -> render frames on CPU nodes; slot free (06 heaving or showcase)
Thu 17 Dec         04 and 06 end (Sat 19 Dec if the trims buy nothing)
Sun 20 Dec         07 rotor ends at 1.15 s
Mon 21 Dec         deadline
```

## 4. How early problems get caught

**At each restart (17:20 and 18:20 today, Mon 09:30):** the restart is accepted with only the
intended configuration changes, the particle count drops by the expected 20–35 % within 3
intervals, and the total strength changes by less than 1 %. If a restart is refused, the chain
script cancels the remaining links. I then put the old settings back and resubmit the chain
before 23:00, with `--begin` set to Monday 09:00.

**Automatic stop rules on every interval** (a watcher started by the chain script, like the
existing GPU logger; it is tested against the current good logs before it is enabled):

| Check | 04 / 06 | 07 rotor | 03 wing |
|---|---|---|---|
| Particle count | > 1.3× the expected count for that time | outside 0.15–0.3 M before t = 0.05, then > 1.5 M | > 3 M cap reached |
| Wall time per interval | > 600 s for 10 intervals | > 90 s for 50 intervals | > 400 s for 10 |
| Interface mismatch (FVM vs particles), max over faces | > 0.3 U for 10 intervals (now 0.10) | > 0.15 U (now 4–5 % at x+) | > 0.3 U |
| Divergence / projection share | > 1e-2 | > 1e-2 | — |
| NaN, particle-state error, coupling not converged, no log change for 60 min | stop | stop | stop |

**Quality checkpoints, read by me:**
- **First 2 periods after each restart (04: t ≈ 28–40 s; 06: t ≈ 25–36 s):** mean C_D and C_L rms
  against the 2 periods before it. A step larger than the period-to-period spread (~3 %) means
  the trims changed the physics: I revert them.
- **04 at t = 48 s (8 periods):** A_y* and C_L rms against Verma & De (0.65 and 0.15). Now
  A_y* = 0.74 and C_L rms = 0.65 at t = 20–27.5 s, still in the growth phase; the audit checks
  why C_L rms is 4× the reference.
- **06 at t = 36 s:** upstream St (now 0.197; reference 0.19) and C_D (now 1.19; reference 1.08),
  and whether the downstream cylinder has locked to the upstream frequency (not yet at t = 20 s).
- **Rotor at t = 0.01, 0.05 and 0.1 s:** the rotor thread's smoke test (particle count, divergence
  ≤ 0.01), then C_T and C_P after the spin-up against Bartl (0.76–0.87 and 0.36–0.45).
- **Interface continuity:** FVM and particle velocity on the transfer surface and across the blend
  cells, from the field frames, once per day per case.

**Reports:** a status at the start of each day (forces against the reference, particle count,
cost, ETA), and an alert as soon as any stop rule fires.
