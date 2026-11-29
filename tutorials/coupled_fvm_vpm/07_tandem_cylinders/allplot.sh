#!/bin/bash
set -e

cd "$(dirname "$0")"

# Compare each coupled run with its FVM-only run in reference_flow/ (the heaving run has none):
# forces, phase averages, spectra, lift phase, heave, wake profiles, circulation budget and
# coupling diagnostics, written to figures/<run>/; then the comparison with the published values
# of assets/published_values.csv, written to figures/. Each script waits, with a message, for data
# that are not there yet.
python -m assets.plot_results --run fixed
python -m assets.plot_results --run heaving
python -m assets.plot_results --run fixed_re100
python -m assets.plot_validation

# The animation in assets/ is redrawn only from a finished run of the fixed cylinders.
if python -c "import numpy as np, sys; t = np.genfromtxt('samples/fixed/downstream/forces_history.csv', delimiter=',', names=True, dtype=None, encoding='utf-8')['time']; sys.exit(int(t[-1] < 200.0 - 1e-6))" 2>/dev/null; then
    python -m assets.render_tandem_cylinders_animation
else
    echo "animation: waits for the fixed cylinders to reach t = 200 s"
fi
