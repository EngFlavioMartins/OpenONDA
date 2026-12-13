#!/bin/bash
# Spectra, energy budget per wavenumber, velocity-gradient invariants and the numbers of the
# README, from the backups of the four runs; then the particle scenes and animations.
set -e

cd "$(dirname "$0")/.."

python -m postprocessing.turbulence_statistics collision_dns collision_les_cusp --invariant-times 7
python -m postprocessing.turbulence_statistics leapfrog_dns leapfrog_les_cusp --invariant-times 16.5
# Times a run does not reach are left out
for model in dns les_cusp; do
  python -m postprocessing.energy_transfer collision_$model --times 2 4 5.5 6.5 7 7.5
  python -m postprocessing.energy_transfer leapfrog_$model --times 4 8 12 14 16 18 19.5
done
python -m postprocessing.summary
python -m postprocessing.render_rings
