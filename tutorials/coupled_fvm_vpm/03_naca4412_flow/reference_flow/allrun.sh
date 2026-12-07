#!/bin/bash
set -e

cd "$(dirname "$0")"

# The solver of the wing comparison, the same for the coupled run and its reference: the frozen
# export of commit 9a8eebc2
export PYTHONPATH=${WING_SOLVER:-$HOME/openonda_runs/wing/solver_9a8eebc2}
# MPI ranks keep the CPUs of this shell (Open MPI otherwise binds them from core 0 up, onto other
# runs); WING_REFERENCE_CPUS pins them to a CPU list
export PRTE_MCA_hwloc_default_binding_policy=none
if [ -n "${WING_REFERENCE_CPUS:-}" ]; then
    taskset -cp "$WING_REFERENCE_CPUS" $$ > /dev/null
fi

# A run never replaces an earlier one: delete that first with ./allclean.sh --all or
# ./allclean.sh --case_name <name>.
if [ -n "$(find -L solution samples -mindepth 1 -maxdepth 1 2> /dev/null)" ]; then
    echo "solution/ or samples/ holds an earlier run: delete it first with ./allclean.sh" >&2
    exit 1
fi

# Simulate from t = 0.
python setup.py "$@"
