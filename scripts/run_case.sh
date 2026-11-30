#!/usr/bin/env bash
# Run the pipeline stages of one case in order.
#
#   scripts/run_case.sh <config.yaml> [stage ...]
#
# Stages (default: all, in this order):
#   prepare train postprocess encoder aggregate calibrate cases figures
#
# Extra options for every command (e.g. "--overlay my_paths.yaml") can be
# given in TUMOR_LDNET_ARGS. Each stage writes under paths.runs of the
# configuration; see the README for what each one produces.
set -euo pipefail

if [ $# -lt 1 ]; then
    sed -n '2,11p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
fi
config=$1
shift
stages=("$@")
if [ ${#stages[@]} -eq 0 ]; then
    stages=(prepare train postprocess encoder aggregate calibrate cases figures)
fi
read -r -a extra <<< "${TUMOR_LDNET_ARGS:-}"

run() {
    echo "==> tumor-ldnet $*" >&2
    tumor-ldnet "$@" -c "$config" "${extra[@]}"
}

omegas() {
    python -c 'import sys; from tumor_ldnet.config import load_config
print(" ".join(f"{w:g}" for w in load_config(sys.argv[1]).calibration.omega_grid))' "$config"
}

for stage in "${stages[@]}"; do
    case $stage in
        prepare) run prepare-data ;;
        train) run train-ldnet ;;
        postprocess) run postprocess-ldnet ;;
        encoder) run train-encoder ;;
        aggregate) run map --target aggregate ;;
        calibrate)
            run calibrate design
            for w in $(omegas); do run calibrate fit --omega "$w"; done
            run calibrate coverage
            run calibrate volume-error
            run calibrate select
            ;;
        cases)
            for t in caseA caseB; do
                run map --target "$t"
                run laplace --target "$t"
                run nuts --target "$t"
            done
            ;;
        figures)
            run figure-data
            run figures
            ;;
        *)
            echo "unknown stage: $stage" >&2
            exit 1
            ;;
    esac
done
