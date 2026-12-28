#!/bin/bash
set -e

cd "$(dirname "$0")"

for case in single in_phase anti_phase; do
    python setup.py "$case"
done
