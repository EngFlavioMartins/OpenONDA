#!/bin/bash
set -e

cd "$(dirname "$0")"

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
