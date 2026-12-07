#!/bin/bash
set -e

cd "$(dirname "$0")"

# Forces, motion, path, response against Verma and De (2022), phase averages, spectra, wake
# profiles, circulation budget and coupling diagnostics, written to figures/. Each figure waits,
# with a message, for data that are not there yet.
python -m assets.plot_results

# The animation in assets/ is redrawn only from a finished run, 20 natural periods.
if python -c "import numpy as np, sys; t = np.genfromtxt('samples/forces_history.csv', delimiter=',', names=True)['time']; sys.exit(int(t[-1] < 120.0 - 1e-6))" 2>/dev/null; then
    python -m assets.render_oscillating_cylinder_animation
else
    echo "animation: waits for the run to reach t = 120 s"
fi
