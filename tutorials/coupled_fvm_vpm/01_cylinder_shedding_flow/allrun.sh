#!/bin/bash
set -e

cd "$(dirname "$0")"

# Calibration study of the coupling. Each run changes the setting that README.md names for its series,
# writes to solution/study_2026-12/<name> and resumes from its latest coupled backup. The errors are
# measured against the references of reference_flow/allrun.sh by postprocessing/validate.py.

run() { python setup.py --name "$@"; }

# Baseline: Re = 150, h = 0.04 D, N = 5, faces at -2.4, 4.4 and +-2.4 D, transfer inset 8.75 cells.
# It ends at 120 s, so that both averaging windows of the study have a baseline.
run base --end-time 120
run base_300 --reynolds-number 300

# No closure in either solver
run dns_100 --reynolds-number 100 --closure dns
run dns --closure dns
run dns_300 --reynolds-number 300 --closure dns

# B. First estimate of the boundary data, one FVM solve per interval. Blag stops at the particle
# prediction; Bext adds the extrapolated change by the vorticity transfer. The solver extrapolates
# from converged intervals only, so Bext has a tolerance that every interval meets.
run Blag --coupling-iterations 1
run Bext --coupling-tolerance 1000

# X. Downstream face, named after its distance in mean recirculation lengths L_r of the reference:
# 1.96 D at Re = 100, 1.58 D at Re = 150 and 1.17 D at Re = 300
run X1.5_100 --reynolds-number 100 --box-downstream 2.94
run X2.5_100 --reynolds-number 100 --box-downstream 4.90
run X1.2 --box-downstream 1.89
run X1.8 --box-downstream 2.83
run X1.5_300 --reynolds-number 300 --box-downstream 1.75
run X2.5_300 --reynolds-number 300 --box-downstream 2.92

# L. Side faces, with the inflow ramped over 2 s and statistics from 60 s: the impulsive start stops
# the run at 1.2 D. L2.4 has the box of the baseline and shows the effect of the ramp alone.
run L1.2 --box-side 1.2 --inflow-ramp 2 --mismatch-limit 0.3 --end-time 120
for side in 1.6 2.4; do run L$side --box-side $side --inflow-ramp 2 --end-time 120; done

# R. Cell size, with the particle spacing, the time steps and the widths of the interface layers
for h in 0.08 0.06 0.03; do run R$h --cell-size $h; done

# T. Transfer surface 3 cells from the outer FVM boundary, the band blended with weight 0.3
run T0.3 --band-blending 0.3

# N. FVM steps per coupling interval
for n in 1 6; do run N$n --fvm-substeps $n; done

# F. Start of the outflow fringe, 15 m before the end of the particle domain: 30 and 45 D instead of
# 15 D, and 45 D at Re = 300 and with the downstream face of X1.2
run F30 --wake-end 45 --end-time 120
run F45 --wake-end 60 --end-time 120
run F45_300 --wake-end 60 --reynolds-number 300
run F45_X1.2 --wake-end 60 --box-downstream 1.89
