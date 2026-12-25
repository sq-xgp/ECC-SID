#!/usr/bin/env bash
# Four independent single-GPU workers. No multi-GPU collectives.
set -euo pipefail
umask 077
run=$1
qwen=$2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec 9>"$run/.queue"
flock -n 9 || { echo "Queue already running"; exit 1; }
py=${PYTHON_BIN:-python}
source "$(dirname "$0")/gpu_dispatch.sh"
for module in rec_train rec_eval; do
    jobs=()
    for variant in sid item; do
        for kind in cloud edge; do
            if [[ "$module" = rec_train && -f "$run/$variant/$kind/done.json" ]]; then
                echo "Reuse $variant $kind"
                continue
            fi
            if [[ "$module" = rec_eval && -s "$run/$variant/${kind}_results.json" ]]; then
                echo "Already evaluated $variant $kind"
                continue
            fi
            gpu_job "$module" "$run/$variant" "$kind" &
            jobs+=("$!")
        done
    done
    err=0
    for pid in "${jobs[@]}"; do wait "$pid" || err=1; done
    if [ "$err" != 0 ]; then echo "failed $module"; exit 1; fi
    echo "finished $module"
done
