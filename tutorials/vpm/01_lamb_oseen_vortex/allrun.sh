#!/bin/bash
set -e

cd "$(dirname "$0")"

# A run never replaces an earlier one: delete that first with ./allclean.sh --all or
# ./allclean.sh --case_name <name>.
if [ -n "$(find -L solution samples -mindepth 1 -maxdepth 1 2> /dev/null)" ]; then
    echo "solution/ or samples/ holds an earlier run: delete it first with ./allclean.sh" >&2
    exit 1
fi

python -m rwm_ensemble dipole --number-of-realizations 28
python -m rwm_ensemble merging --number-of-realizations 14
for pair in dipole merging; do
    python setup.py $pair cs
    python setup.py $pair dvh
    python setup.py $pair gbd --turbulence cusp
    python setup.py $pair gbd --turbulence dns
    # Spacing refinement
    for ratio in 0.3 0.15; do
        python setup.py $pair cs --spacing-ratio $ratio
        python setup.py $pair gbd --turbulence cusp --spacing-ratio $ratio
    done
done
# Ensemble mean of the RWM realizations, then the vortex centres, radii and plane fields in samples/
python -m postprocessing.postprocess --aggregate-rwm
python -m postprocessing.postprocess --extract-fields
# Image count, conservation and effective viscosity of every run
python -m postprocessing.planar_summary
