#!/bin/bash
set -e

cd "$(dirname "$0")"

# Every command starts its run, or continues it from the latest backup.
for pair in dipole merging; do
    python -m rwm_ensemble $pair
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
# Mean of the random walks, then the vortex centres, radii and orientation of the other runs
python -m postprocessing.postprocess --aggregate-rwm
python -m postprocessing.postprocess --extract-fields
# Beside the exact translation and the merger experiment
python -m postprocessing.reference_comparison
# Image count, conservation and effective viscosity of every run
python -m postprocessing.planar_summary
