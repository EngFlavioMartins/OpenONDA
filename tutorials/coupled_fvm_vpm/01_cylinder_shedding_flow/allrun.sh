#!/bin/bash
set -e

cd "$(dirname "$0")"

# Calibration study of the coupling interface: 18 coupled runs, each written to
# solution/sensitivity_analysis/<label>_<settings> and resumed from its latest coupled backup. The
# labels, groups and roles are those of the paper, listed in one map beside the run data:
# ~/openonda_runs/coupled_fvm_vpm/01_cylinder_shedding_flow/assets/cases.json.
#
# The study starts from the baseline D5, the largest FVM box (margin 4.0 D, a conservative first
# guess). The box group D1-D5 is compared with D5 and selects D3 (margin 2.4 D). The groups
# H, B, N, I and P each change one setting of the selected setup D3: h = 0.04 m cells and
# particles, dt_FVM = 0.008 s, N = 5, FVM box margin 2.4 D, transfer inset 8.75 cells, coupling
# iterations to the tolerance 1e-5 from a linear first estimate. Every error is measured against
# the FVM-only reference (reference_flow/allrun.sh). Runs end at t = 55 s unless noted (the stored
# runs were continued to t = 100 s).
#
# Folder names: <label>_box<margin>_sub<N>_inset<cells>, then one suffix per setting changed from
# D3: _h<cell size>, _hp<particle spacing>, _k<coupling iterations>, _tol<tolerance>, _const.

run() { python setup.py --box-margin 2.4 --transfer-inset 8.75 --end-time 55 "$@"; }

# D. FVM box margin upstream and sideways (the downstream face 2 D farther): how far the particle
# boundary data can come from the body. D5 is the baseline of the study; D3 is the selected setup,
# run to 100 s: its 40-55 s window against its later whole periods measures the uncertainty of the
# statistics window of every other run.
python setup.py --box-margin 4.0 --fvm-substeps 5 --transfer-inset 8.75 --end-time 55 --name D5_box4.0_sub5_inset8.75
run --fvm-substeps 5 --end-time 100 --name D3_box2.4_sub5_inset8.75
for pair in D1:1.6 D2:2.0 D4:3.2; do
    label=${pair%%:*}; margin=${pair##*:}
    python setup.py --box-margin $margin --fvm-substeps 5 --transfer-inset 8.75 --end-time 55 \
        --name ${label}_box${margin}_sub5_inset8.75
done

# H. Cell size at the fixed coupling interval 0.048 s: cells of 0.08 m (N = 3) and 0.06 m (N = 4),
# the FVM step, particle spacing and interface widths scaled with the cells, against h = 0.04 m at
# N = 6 (N6).
run --fvm-substeps 3 --cell-size 0.08 --name H1_box2.4_sub3_inset8.75_h0.08
run --fvm-substeps 4 --cell-size 0.06 --name H2_box2.4_sub4_inset8.75_h0.06

# B. Boundary data: one pass from the lagged data, the tolerances 1e-3 and 1e-4 from the linear
# first estimate, and the tolerance 1e-5 from the previous-change (constant) first estimate. D3 uses
# the tolerance 1e-5 from the linear estimate.
run --fvm-substeps 5 --coupling-iterations 1 --name B1_box2.4_sub5_inset8.75_k1
run --fvm-substeps 5 --coupling-tolerance 1e-3 --name B2_box2.4_sub5_inset8.75_tol1e-3
run --fvm-substeps 5 --coupling-tolerance 1e-4 --name B3_box2.4_sub5_inset8.75_tol1e-4
run --fvm-substeps 5 --first-estimate constant --name B4_box2.4_sub5_inset8.75_const

# N. VPM time step dt_VPM = N dt_FVM at the FVM step of D3, from a transfer every FVM step (N = 1)
# to N = 6, near the interval at which the coupler's particle-strain limit starts to shorten it.
for n in 1 2 3 6; do run --fvm-substeps $n --name N${n}_box2.4_sub${n}_inset8.75; done

# I. Transfer inset, the distance in cells from the outer FVM boundary to the transfer surface, in
# the box of D3: how close to the boundary the FVM vorticity may be handed to the particles.
for inset in 4 14; do
    python setup.py --box-margin 2.4 --fvm-substeps 5 --transfer-inset $inset --end-time 55 \
        --name I${inset}_box2.4_sub5_inset${inset}
done

# P. Particles twice as coarse as the cells of D3.
run --fvm-substeps 5 --particle-spacing 0.08 --name P2_box2.4_sub5_inset8.75_hp0.08
