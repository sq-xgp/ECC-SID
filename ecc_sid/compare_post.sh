#!/usr/bin/env bash
# Start after compare_train.sh, or in parallel to wait for the workers.
set -euo pipefail
umask 077
run=$1
qwen=$2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
py=${PYTHON_BIN:-python}
until grep -q '^finished rec_eval' "$run/process.log"; do
    if grep -q '^failed' "$run/process.log"; then exit 1; fi
    sleep 15
done
for stage in validate test bench; do
    # Only one GPU, shared serially by both variants for matched measurements.
    while true; do
        gpu=$(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F, '!picked && $2+0<64 && $3+0==0 {print $1; picked=1}')
        if [[ -n "$gpu" ]] && [[ -z "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)" ]]; then break; fi
        sleep 30
    done
    echo "Starting $stage on idle card $gpu"
    CUDA_VISIBLE_DEVICES="$gpu" "$py" -u -m ecc_sid.compare_run "$run" --qwen "$qwen" --stage "$stage"
done
"$py" -u -m ecc_sid.compare_report "$run"
