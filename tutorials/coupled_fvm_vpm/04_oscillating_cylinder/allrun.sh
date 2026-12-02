#!/bin/bash
set -e

cd "$(dirname "$0")"

# Remove previous output and simulate the cylinder of Verma and De (2022) from t = 0.
./allclean.sh
python setup.py "$@"
