#!/usr/bin/env bash
# One background scheduler per run. A lock reserves each selected GPU within this run.
set -euo pipefail
umask 077
run=$(realpath "$1")
qwen=$(realpath "$2")
py=${PYTHON_BIN:-python}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec 9>"$run/.queue"
flock -n 9 || { echo "Queue already running"; exit 1; }
for variant in item sid sbert; do test -f "$run/$variant/views.json"; done
for side in cloud edge; do test -f "$run/sid/$side/done.json"; done

gpu_job() (
    local module=$1 dir=$2 side=$3 card free peak
    shift 3
    case "$module/$side/${dir##*/}" in
        rec_train/cloud/sbert) peak=36 ;;
        rec_train/cloud/item) peak=24 ;;
        rec_eval/cloud/item) peak=14 ;;
        rec_eval/cloud/*) peak=28 ;;
        */edge/*) peak=8 ;;
        *) exit 2 ;;
    esac
    export ECC_SID_PEAK_MIB=$((peak*1024))
    while true; do
        while read -r card free; do
            (( free >= ECC_SID_PEAK_MIB + 15360 )) || continue
            exec 8>"$run/.gpu.$card"
            flock -n 8 || continue
            free=$(nvidia-smi -i "$card" --query-gpu=memory.free --format=csv,noheader,nounits)
            if (( free >= ECC_SID_PEAK_MIB + 15360 )); then
                export CUDA_VISIBLE_DEVICES="$card"
                echo "${module#rec_} GPU $card $(date -u) freeMiB=$free peakGiB=$peak reserveGiB=15"
                "$py" -u -m "ecc_sid.$module" "$dir" --qwen "$qwen" --kind "$side" "$@" >>"$dir/$side.$module.log" 2>&1
                exit
            fi
            flock -u 8
        done < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | tr -d ',' | sort -k2,2nr -k1,1n)
        echo "waiting for GPU memory $(date -u)"
        sleep 15
    done
)
worker() (
    local variant=$1 side=$2 dir="$run/$1"
    local -a args=()
    if [[ ! -f "$dir/$side/done.json" ]]; then
        if [[ -f "$dir/$side/pre_validation.pt" ]]; then args=(--resume pre_validation.pt); fi
        gpu_job rec_train "$dir" "$side" "${args[@]}"
    fi
    until [[ -f "$dir/cloud/done.json" && -f "$dir/edge/done.json" ]]; do sleep 15; done
    if ! grep -qs '"realtime2"' "$dir/${side}_results.json"; then
        gpu_job rec_eval "$dir" "$side"
    fi
    echo "complete $(date -u)"
)
pids=()
for side in cloud edge; do
    for variant in sbert sid item; do
        worker "$variant" "$side" >>"$run/$variant/$side.schedule.log" 2>&1 &
        pids+=("$!")
        sleep 1
    done
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if (( status != 0 )); then exit 1; fi
if [[ "${ECC_SID_EXTERNAL_AUDIT:-0}" != 1 ]]; then
    "$py" -m ecc_sid.standalone_report "$run"
fi
