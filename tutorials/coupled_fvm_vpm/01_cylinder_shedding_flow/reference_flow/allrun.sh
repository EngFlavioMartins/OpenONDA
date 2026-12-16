#!/bin/bash
set -e

cd "$(dirname "$0")"

# A run never replaces an earlier one: delete that first with ./allclean.sh --all or
# ./allclean.sh --case_name <name>.
if [ -n "$(find -L solution samples -mindepth 1 -maxdepth 1 2> /dev/null)" ]; then
    echo "solution/ or samples/ holds an earlier run: delete it first with ./allclean.sh" >&2
    exit 1
fi

# Simulate every case from t = 0.
# The references of the coupled study (allrun.sh one level up), on its cells and FVM step.
for re in 100 150 300; do
    python setup.py --reynolds-number $re --name les_Re${re}_h0.04
    python setup.py --reynolds-number $re --closure dns --name dns_Re${re}_h0.04
done
# The cell sizes of series R, with the FVM step refined with the cells
for h in 0.08 0.06 0.03; do
    python setup.py --cell-size $h --name les_Re150_h$h
done
