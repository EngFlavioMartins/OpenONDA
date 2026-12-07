#!/bin/bash

cd "$(dirname "$0")"

# Delete saved results. A run is deleted only when named, so that a final run is never lost by
# accident:
#   ./allclean.sh --case_name <name>   only solution/<name>/ and samples/<name>/
#   ./allclean.sh --all                everything in solution/ and samples/, and figures/
# The mesh and the case inputs stay. When solution/ or samples/ is a link (to the data folder), the
# link stays and its contents go.
usage="usage: ./allclean.sh --case_name <name> | --all"
case "${1:-}" in
    --case_name | --case-name)
        name=${2:-}
        if [ -z "$name" ] || [ "${name:0:1}" = / ] || [[ "/$name/" == */../* ]]; then
            echo "$usage" >&2
            exit 1
        fi
        if [ ! -e "solution/$name" ] && [ ! -e "samples/$name" ]; then
            echo "there is no solution/$name or samples/$name" >&2
            exit 1
        fi
        rm -rf "solution/$name" "samples/$name"
        ;;
    --all | -all)
        for folder in solution samples; do
            if [ -L "$folder" ]; then
                find "$folder/" -mindepth 1 -maxdepth 1 -exec rm -rf {} +
            else
                rm -rf "$folder"
            fi
        done
        rm -rf figures
        ;;
    *)
        echo "$usage" >&2
        exit 1
        ;;
esac
