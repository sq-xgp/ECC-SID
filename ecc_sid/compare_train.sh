#!/usr/bin/env bash
# Four independent single-GPU workers. No multi-GPU collectives.
set -euo pipefail
umask 077
run=$1
qwen=$2
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
read -ra gpu <<< "${GPUS:-0 1 2 3}"
test "${#gpu[@]}" = 4
for i in "${gpu[@]}"; do
    if [ -n "$(nvidia-smi -i "$i" --query-compute-apps=pid --format=csv,noheader)" ]; then
        echo "GPU $i already occupied"
        exit 1
    fi
done
worker() {
    local variant=$1 kind=$2 gpu_id=$3 module=$4
    CUDA_VISIBLE_DEVICES="$gpu_id" "${PYTHON_BIN:-python}" -u -m "ecc_sid.$module" "$run/$variant" \
        --qwen "$qwen" --kind "$kind" > "$run/$variant/$kind.$module.log" 2>&1
}
for module in rec_train rec_eval; do
    jobs=()
    for variant in sid item; do
        for kind in cloud edge; do
            if [[ "$module" = rec_train && -f "$run/$variant/$kind/done.json" ]]; then
                echo "Reuse $variant $kind"
                continue
            fi
            worker "$variant" "$kind" "${gpu[${#jobs[@]}]}" "$module" &
            jobs+=("$!")
        done
    done
    err=0
    for pid in "${jobs[@]}"; do wait "$pid" || err=1; done
    if [ "$err" != 0 ]; then echo "failed $module"; exit 1; fi
    echo "finished $module"
done
