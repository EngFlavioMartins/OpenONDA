#!/bin/bash
set -e

cd "$(dirname "$0")"

# A run never replaces an earlier one: delete that first with ./allclean.sh --all or
# ./allclean.sh --case_name <name>.
if [ -n "$(find -L solution samples -mindepth 1 -maxdepth 1 2> /dev/null)" ]; then
    echo "solution/ or samples/ holds an earlier run: delete it first with ./allclean.sh" >&2
    exit 1
fi

python setup.py collision_les_cusp
python setup.py collision_les
python setup.py collision_dns
python setup.py leapfrog_les_cusp
python setup.py leapfrog_les
python setup.py leapfrog_dns
