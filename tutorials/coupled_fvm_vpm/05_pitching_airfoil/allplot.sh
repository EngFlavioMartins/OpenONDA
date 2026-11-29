#!/bin/bash
set -e

cd "$(dirname "$0")"

# Compare each coupled run with its FVM-only run in reference_flow/: forces, phase averages,
# harmonics, spectra, wake profiles, circulation budget and coupling diagnostics, written to
# figures/ (the default motion) and figures/<run>/ (the two points of Zaman et al.); then the
# comparison with the published values of assets/published_values.csv. Each script waits, with a
# message, for data that are not there yet.
python -m assets.plot_results
python -m assets.plot_results --run re_500_pitch_13.5_f_0.63662
python -m assets.plot_results --run re_500_pitch_13.5_f_0.95493
python -m assets.plot_validation

# The animation in assets/ is redrawn only from a finished run of the default motion.
if python -c "import numpy as np, sys; t = np.genfromtxt('samples/forces_history.csv', delimiter=',', names=True)['time']; sys.exit(int(t[-1] < 50.0 - 1e-6))" 2>/dev/null; then
    python -m assets.render_pitching_airfoil_animation
else
    echo "animation: waits for the coupled run to reach t = 50 s"
fi
