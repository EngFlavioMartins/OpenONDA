#!/bin/bash
set -e

cd "$(dirname "$0")"

# Every command starts its run, or continues it from the latest backup.
for mode in moving static; do
    for angle in -10 -5 -2 0 2 5 8 10 12 15; do
        python setup.py --mode $mode --angle $angle
    done
done
