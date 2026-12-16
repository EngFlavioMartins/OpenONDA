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

# DNS. The same boxes without a closure at the three Reynolds numbers
for re in 100 150 300; do run dns_Re$re --reynolds-number $re --closure dns; done

# X. Downstream face at 0.5 to 2.5 mean recirculation lengths L_r of the reference: 1.96 D at Re = 100, 1.58 D
# at Re = 150, 1.17 D at Re = 300. The mesher needs x+ >= 0.82 D. Faces up to 1 L_r take the ramp and the wider limit.
near=(--inflow-ramp 2 --mismatch-limit 0.3)
for x in 0.98 1.47 1.96; do run X${x}_Re100 --reynolds-number 100 --box-downstream $x "${near[@]}"; done
for x in 2.94 4.90; do run X${x}_Re100 --reynolds-number 100 --box-downstream $x; done
run X1.26_Re150 --box-downstream 1.26 "${near[@]}"
for x in 1.89 2.83; do run X${x}_Re150 --box-downstream $x; done
for x in 0.84 0.88 1.17; do run X${x}_Re300 --reynolds-number 300 --box-downstream $x "${near[@]}"; done
for x in 1.75 2.92; do run X${x}_Re300 --reynolds-number 300 --box-downstream $x; done
