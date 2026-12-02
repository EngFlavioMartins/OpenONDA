#!/bin/bash
set -e

cd "$(dirname "$0")"

# Cells and velocity magnitude of the last saved step on z = 0, written to figures/cartesian_mesher_slice.png
python -m assets.plot_mesh_slice
