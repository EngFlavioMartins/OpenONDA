#!/bin/bash
set -e

cd "$(dirname "$0")"

# Calibration study of the coupling interface. Each coupled run changes one setting of the baseline,
# writes to solution/study_2026-12/<name> and resumes from its latest coupled backup. The series are
# described in README.md; the errors are measured against reference_flow/allrun.sh.

run() { python setup.py --name "$@"; }

# Baseline: Re = 150, h = 0.04 D, N = 5, faces at -2.4, 4.4 and +-2.4 D, transfer inset 8.75 cells
run base

# L. Side faces, with the inflow ramped over 2 s: the impulsive start stops the run at 1.2 D. Near
# faces see more of the startup vortex in the first intervals, so their mismatch limit is wider.
run L1.2 --box-side 1.2 --inflow-ramp 2 --mismatch-limit 0.3
for side in 1.6 2.4; do run L$side --box-side $side --inflow-ramp 2; done

# R. Particle spacing against the size of the vortex cores at the handover, with the cells, the FVM
# step, the coupling interval and the interface widths
for h in 0.08 0.06 0.03; do run R$h --cell-size $h; done

# T. Transfer surface 3 cells from the outer FVM boundary, the band blended with weight 0.3
run T3 --band-blending 0.3

# N. FVM steps per coupling interval
for n in 1 6; do run N$n --fvm-substeps $n; done

# X. Downstream face against the formation length L_f of the reference: 2.03 D at Re = 100, 1.31 D at
# Re = 300. The mesher needs x+ >= 0.82 D.
for x in 1.00 1.52 2.04 3.04 5.08; do
    run X${x}_Re100 --reynolds-number 100 --box-downstream $x --mismatch-limit 0.3
done
for x in 0.84 1.00 1.32 1.96 3.28; do
    run X${x}_Re300 --reynolds-number 300 --box-downstream $x --mismatch-limit 0.3
done
