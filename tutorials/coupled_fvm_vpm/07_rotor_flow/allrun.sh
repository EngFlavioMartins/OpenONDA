#!/bin/bash
set -e

cd "$(dirname "$0")"

# A run never replaces an earlier one: delete that first with ./allclean.sh --all or
# ./allclean.sh --case_name <name>. The pre-run test and coarse checks have their own folders.
if [ -n "$(find -L solution samples -mindepth 1 -maxdepth 1 ! -name 'pre_run' ! -name 'coarse*' 2> /dev/null)" ]; then
    echo "solution/ or samples/ holds an earlier run: delete it first with ./allclean.sh" >&2
    exit 1
fi

# Simulate from t = 0.
python setup.py "$@"
