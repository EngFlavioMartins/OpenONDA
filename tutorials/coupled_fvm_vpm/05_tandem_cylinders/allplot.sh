#!/bin/bash
set -e

cd "$(dirname "$0")"

# Forces, phase averages, spectra, lift phase, heave, wake profiles, circulation budget and
# coupling diagnostics of each run, written to figures/<run>/, and the fixed run against
# Papaioannou et al. (2006). Each figure waits, with a message, for data that are not there yet.
python -m assets.plot_results --run fixed
python -m assets.plot_results --run heaving

# The animation in assets/ is redrawn only from a finished run of the fixed cylinders.
if python -c "import numpy as np, sys; t = np.genfromtxt('samples/fixed/downstream/forces_history.csv', delimiter=',', names=True, dtype=None, encoding='utf-8')['time']; sys.exit(int(t[-1] < 110.4 - 1e-6))" 2>/dev/null; then
    python -m assets.render_tandem_cylinders_animation
else
    echo "animation: waits for the fixed cylinders to reach t = 110.4 s"
fi
