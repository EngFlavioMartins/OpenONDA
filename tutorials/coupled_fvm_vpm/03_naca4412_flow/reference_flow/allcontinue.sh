#!/bin/bash
set -e

cd "$(dirname "$0")"

# MPI ranks keep the CPUs of this shell (Open MPI otherwise binds them from core 0 up, onto other
# runs); WING_REFERENCE_CPUS pins them to a CPU list
export PRTE_MCA_hwloc_default_binding_policy=none
if [ -n "${WING_REFERENCE_CPUS:-}" ]; then
    taskset -cp "$WING_REFERENCE_CPUS" $$ > /dev/null
fi

# Continue from the latest accepted FVM backup.
python setup.py "$@"
