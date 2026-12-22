#!/bin/bash
# Spectra, energy budget per wavenumber, velocity-gradient invariants and the numbers of the
# README, from the backups of every run in solution/; then the particle scenes and animations.
set -e

cd "$(dirname "$0")/.."

# Times a run does not reach are left out
for run in solution/collision_*/; do
  case=$(basename "$run")
  python -m postprocessing.turbulence_statistics "$case" --invariant-times 6 8
  python -m postprocessing.energy_transfer "$case" --times 6 7 8 10 12
done
for run in solution/leapfrog_*/; do
  case=$(basename "$run")
  python -m postprocessing.turbulence_statistics "$case" --invariant-times 10 20
  python -m postprocessing.energy_transfer "$case" --times 5 10 15 19.5
done
python -m postprocessing.summary
python -m postprocessing.render_rings
