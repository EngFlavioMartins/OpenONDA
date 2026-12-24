#!/bin/bash
set -e

cd "$(dirname "$0")"

# The references of the coupled study (allrun.sh one level up), on its cells and FVM step. Each case
# continues from its latest accepted FVM backup; a case without one starts from t = 0.
for re in 100 150 300; do
    # The baseline of the study and its series L and F are averaged up to 120 s
    if [ $re = 150 ]; then end=120; else end=60; fi
    python setup.py --reynolds-number $re --end-time $end --name les_Re${re}_h0.04
    python setup.py --reynolds-number $re --closure dns --name dns_Re${re}_h0.04
done
# The cell sizes of series R, with the FVM step refined with the cells
for h in 0.08 0.06 0.03; do
    python setup.py --cell-size $h --name les_Re150_h$h
done
# Blockage: outer boundaries two and four times as far away, so slip walls 64 and 128 D apart
for re in 100 150 300; do
    python setup.py --reynolds-number $re --domain-scale 2 --name les_Re${re}_h0.04_H64
done
python setup.py --domain-scale 4 --name les_Re150_h0.04_H128
# Cells away from the body: the fine cells in a box of twice the margin
python setup.py --fine-box-margin 4.8 --name les_Re150_h0.04_margin4.8
