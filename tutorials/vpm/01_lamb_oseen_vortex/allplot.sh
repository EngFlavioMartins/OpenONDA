#!/bin/bash
set -e

cd "$(dirname "$0")"

# Ensemble mean of the RWM realizations, then the vortex centres, radii and plane fields in samples/
python -m assets.postprocess --aggregate-rwm
python -m assets.postprocess --extract-fields
