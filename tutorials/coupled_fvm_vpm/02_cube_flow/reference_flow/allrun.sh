#!/bin/bash
set -e

cd "$(dirname "$0")"

# A run never replaces an earlier one: delete that first with ./allclean.sh --all or
# ./allclean.sh --case_name <name>.
if [ -n "$(find -L solution samples -mindepth 1 -maxdepth 1 2> /dev/null)" ]; then
    echo "solution/ or samples/ holds an earlier run: delete it first with ./allclean.sh" >&2
    exit 1
fi

# Run the coarse, medium and fine grids from t = 0.
python setup.py --name "grid_h010125" -h 0.10125
python setup.py --name "grid_h00675" -h 0.0675
python setup.py --name "grid_h0045" -h 0.045
