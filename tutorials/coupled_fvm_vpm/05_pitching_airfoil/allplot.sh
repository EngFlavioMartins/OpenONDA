#!/bin/bash
set -e

cd "$(dirname "$0")"

# Heave, pitch and forces, the comparison with Moriche et al. (2017), phase averages, harmonics,
# spectra, wake profiles, circulation budget and coupling diagnostics, written to figures/. Each
# figure waits, with a message, for data that are not there yet.
python -m assets.plot_results

# The animation in assets/ is redrawn only from a finished run, 14 motion periods.
if python -c "import numpy as np, sys; t = np.genfromtxt('samples/forces_history.csv', delimiter=',', names=True)['time']; sys.exit(int(t[-1] < 62.38 - 1e-6))" 2>/dev/null; then
    python -m assets.render_pitching_airfoil_animation
else
    echo "animation: waits for the run to reach 14 motion periods, t = 62.4 s"
fi
