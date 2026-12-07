#!/bin/bash
set -e

cd "$(dirname "$0")"

# A run never replaces an earlier one: delete that first with ./allclean.sh --all or
# ./allclean.sh --case_name <name>.
if [ -n "$(find -L solution samples -mindepth 1 -maxdepth 1 2> /dev/null)" ]; then
    echo "solution/ or samples/ holds an earlier run: delete it first with ./allclean.sh" >&2
    exit 1
fi

python setup.py --mode moving --angle -10
python setup.py --mode moving --angle -5
python setup.py --mode moving --angle -2
python setup.py --mode moving --angle 0
python setup.py --mode moving --angle 2
python setup.py --mode moving --angle 5
python setup.py --mode moving --angle 8
python setup.py --mode moving --angle 10
python setup.py --mode moving --angle 12
python setup.py --mode moving --angle 15
python setup.py --mode static --angle -10
python setup.py --mode static --angle -5
python setup.py --mode static --angle -2
python setup.py --mode static --angle 0
python setup.py --mode static --angle 2
python setup.py --mode static --angle 5
python setup.py --mode static --angle 8
python setup.py --mode static --angle 10
python setup.py --mode static --angle 12
python setup.py --mode static --angle 15
