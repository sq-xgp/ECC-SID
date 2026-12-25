#!/usr/bin/env bash
# Start after compare_train.sh, or in parallel to wait for the workers.
set -euo pipefail
umask 077
run=$1
qwen=$2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py=${PYTHON_BIN:-python}
source "$(dirname "$0")/gpu_dispatch.sh"
exec 9>"$run/.compare_post"
flock -n 9 || { echo "Comparison already running"; exit 1; }
until grep -q '^finished rec_eval' "$run/process.log"; do
    if grep -q '^failed' "$run/process.log"; then exit 1; fi
    sleep 15
done
for stage in validate test bench; do
    gpu_job compare_run "$run" "$stage"
done
"$py" -u -m ecc_sid.compare_report "$run"
