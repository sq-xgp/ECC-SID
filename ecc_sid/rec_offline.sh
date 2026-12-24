#!/usr/bin/env bash
# Run inside a detached terminal. The two independent models use separate GPUs.
set -eu
umask 077
run=$1
qwen=$2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
python_bin=${PYTHON_BIN:-python}
phase() {
    role=$1
    gpu=$2
    program=$3
    CUDA_VISIBLE_DEVICES="$gpu" "$python_bin" -u -m "ecc_sid.$program" "$run" \
        --qwen "$qwen" --kind "$role" > "$run/$role.$program.log" 2>&1
}
for program in rec_train rec_eval; do
    phase cloud "${CLOUD_GPU:-0}" "$program" & c=$!
    phase edge "${EDGE_GPU:-1}" "$program" & e=$!
    status=0
    wait "$c" || status=1
    wait "$e" || status=1
    if [ "$status" != 0 ]; then echo "failed: $program"; exit 1; fi
    echo "finished: $program"
done
