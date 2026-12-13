#!/bin/bash
set -e

cd "$(dirname "$0")"

# A run never replaces an earlier one: delete that first with ./allclean.sh --all or
# ./allclean.sh --case_name <name>.
if [ -n "$(find -L solution samples -mindepth 1 -maxdepth 1 2> /dev/null)" ]; then
    echo "solution/ or samples/ holds an earlier run: delete it first with ./allclean.sh" >&2
    exit 1
fi

python setup.py dipole cs
python -m rwm_ensemble dipole --number-of-realizations 28
python setup.py dipole dvh
python setup.py dipole gbd
python setup.py merging cs
python -m rwm_ensemble merging --number-of-realizations 14
python setup.py merging dvh
python setup.py merging gbd
# Ensemble mean of the RWM realizations, then the vortex centres, radii and plane fields in samples/
python -m postprocessing.postprocess --aggregate-rwm
python -m postprocessing.postprocess --extract-fields
