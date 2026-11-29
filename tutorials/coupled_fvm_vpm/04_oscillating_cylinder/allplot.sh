#!/bin/bash
set -e

cd "$(dirname "$0")"

# Compare each coupled run with its FVM-only run in reference_flow/: forces, motion, path,
# response, phase averages, spectra, wake profiles, circulation budget and coupling diagnostics,
# written to figures/<run>/ (B1, B2 and the laminar point of Dorogi and Baranyi); then the
# comparison with the published values of assets/published_values.csv, written to figures/. Each
# script waits, with a message, for data that are not there yet.
python -m assets.plot_results --run re_6400_vstar_7.68
python -m assets.plot_results --run re_8300_vstar_9.96
python -m assets.plot_results --run re_150_vstar_5.8837_mstar_10_zeta_0_vacuum
python -m assets.plot_validation

# The animation in assets/ is redrawn only from a finished run of B1, 25 natural periods.
if python -c "import numpy as np, sys; t = np.genfromtxt('samples/re_6400_vstar_7.68/forces_history.csv', delimiter=',', names=True)['time']; sys.exit(int(t[-1] < 192.0 - 1e-6))" 2>/dev/null; then
    python -m assets.render_oscillating_cylinder_animation
else
    echo "animation: waits for B1 to reach t = 192 s"
fi
