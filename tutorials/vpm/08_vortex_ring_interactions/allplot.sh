#!/bin/bash
set -e

cd "$(dirname "$0")"

# The energy of the Smagorinsky runs in free space, as the others sampled it
python -m assets.free_space_energy
# Spectra every 2 s and at the stop, velocity-gradient invariants at t = 7 and 16.5 s
python -m assets.turbulence_statistics collision_dns collision_les collision_les_cusp --invariant-times 7
python -m assets.turbulence_statistics leapfrog_dns leapfrog_les leapfrog_les_cusp --invariant-times 16.5
# Energy budget per wavenumber, with each closure's sink; times a run does not reach are left out
for model in dns les les_cusp; do
  python -m assets.energy_transfer collision_$model --times 2 4 5.5 6.5 7 7.5
  python -m assets.energy_transfer leapfrog_$model --times 4 8 12 14 16 18 19.5
done
python -m assets.plot_histories
python -m assets.plot_spectra
# The numbers of the README
python -m assets.summary
# Particle scenes in figures/ and the three-run animations in assets/
python -m assets.render_rings
