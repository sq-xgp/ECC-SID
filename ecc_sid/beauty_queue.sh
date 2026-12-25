#!/usr/bin/env bash
# Launch once from the repository root. Only takes advisory locks in the run folder.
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
    local module=$1 dir=$2 side=$3 card
    shift 3
    while true; do
        for card in $(nvidia-smi --query-gpu=index --format=csv,noheader,nounits); do
            exec 8>"$run/.gpu.$card"
            flock -n 8 || continue
            if [[ -z "$(nvidia-smi -i "$card" --query-compute-apps=pid --format=csv,noheader)" ]] &&
               nvidia-smi -i "$card" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits |
               awk -F, '($1+0<64 && $2+0==0){ok=1} END{exit !ok}'; then
                export CUDA_VISIBLE_DEVICES="$card"
                echo "${module#rec_} GPU $card $(date -u)"
                "$py" -u -m "ecc_sid.$module" "$dir" --qwen "$qwen" --kind "$side" "$@" >>"$dir/$side.$module.log" 2>&1
                exit
            fi
            flock -u 8
        done
        sleep 30
    done
)
phase() {
    local module=$1 variant side dir status=0 pid
    local -a args jobs=()
    for variant in item sbert sid; do
        dir="$run/$variant"
        for side in cloud edge; do
            args=()
            if [[ $module == rec_train ]]; then
                [[ -f "$dir/$side/done.json" ]] && continue
                if [[ -f "$dir/$side/pre_validation.pt" ]]; then args=(--resume pre_validation.pt); fi
            elif [[ -f "$dir/${side}_results.json" ]] && grep -q '"realtime2"' "$dir/${side}_results.json"; then
                continue
            fi
            gpu_job "$module" "$dir" "$side" "${args[@]}" >>"$dir/$side.schedule.log" 2>&1 &
            jobs+=("$!")
        done
    done
    for pid in "${jobs[@]}"; do wait "$pid" || status=1; done
    return "$status"
}
phase rec_train
phase rec_eval
"$py" -m ecc_sid.standalone_report "$run"
