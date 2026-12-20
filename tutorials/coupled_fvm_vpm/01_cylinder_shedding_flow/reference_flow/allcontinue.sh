#!/bin/bash
set -e

cd "$(dirname "$0")"

# Continue every case of allrun.sh from its latest accepted FVM backup; a case without one starts
# from t = 0.
for re in 100 150 300; do
    python setup.py --reynolds-number $re --name les_Re${re}_h0.04
    python setup.py --reynolds-number $re --closure dns --name dns_Re${re}_h0.04
done
# The cell sizes of series R, with the FVM step refined with the cells
for h in 0.08 0.06 0.03; do
    python setup.py --cell-size $h --name les_Re150_h$h
done
