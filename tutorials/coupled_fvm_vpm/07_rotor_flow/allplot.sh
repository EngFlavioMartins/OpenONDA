#!/bin/bash
set -e

cd "$(dirname "$0")"

# Rotor and blade loads, phase averages, loads against azimuth, spectra, wake lines, circulation
# budget and coupling diagnostics, written to figures/; then the mean C_P and C_T and the wake
# traverses at 1, 3 and 5 D against the Blind Test measurements. Each script waits, with a
# message, for data that are not there yet.
python -m assets.plot_results
python -m assets.plot_validation

# The animation in assets/ is redrawn only from a finished run.
if python -c "import numpy as np, sys; t = np.genfromtxt('samples/blade_forces.csv', delimiter=',', names=True, dtype=None, encoding='utf-8')['time']; sys.exit(int(t[-1] < 1.05 - 1e-6))" 2>/dev/null; then
    python -m assets.render_rotor_flow_animation
else
    echo "animation: waits for the coupled run to reach t = 1.05 s"
fi
