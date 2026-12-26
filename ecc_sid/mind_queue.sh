#!/usr/bin/env bash
set -euo pipefail
umask 077
run=$(realpath "$1")
qwen=$(realpath "$2")
py=${PYTHON_BIN:-python}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
source "$(dirname "$0")/gpu_dispatch.sh"
test -s "$run/frozen.json"

cloud_worker() (
    local dir="$run/$1"
    exec 7>"$dir/.cloud_lock"
    flock -n 7 || { echo "Cloud already running"; exit 1; }
    local -a args=()
    if [[ ! -s "$dir/cloud/done.json" ]]; then
        if [[ -s "$dir/cloud/pre_validation.pt" ]]; then args=(--resume pre_validation.pt); fi
        gpu_job rec_train "$dir" cloud "${args[@]}"
    fi
    if [[ ! -s "$dir/cloud_results.json" ]]; then gpu_job rec_eval "$dir" cloud; fi
    echo "complete $(date -u)"
)
if [[ "${3:-}" == "sid-only" ]]; then
    cloud_worker sid >>"$run/sid/cloud.schedule.log" 2>&1
    exit
fi
exec 9>"$run/.queue"
flock -n 9 || { echo "MIND queue already running"; exit 1; }
pids=()
for v in sid item; do
    cloud_worker "$v" >>"$run/$v/cloud.schedule.log" 2>&1 &
    pids+=("$!")
    sleep 1
done
for r in 1 2 3 4; do
    for v in sid item; do
        target="$run/${v}_rt$r"
        if [[ ! -s "$target/result.json" ]]; then
            gpu_job mind_views "$target" edge >>"$target/edge.schedule.log" 2>&1 &
            pids+=("$!")
        fi
    done
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
exit "$status"
