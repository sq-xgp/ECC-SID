#!/usr/bin/env bash
set -euo pipefail
umask 077
out=$(realpath "$1")
base=$(realpath "$2")
qwen=$(realpath "$3")
py=${PYTHON_BIN:-python}
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
source "$(dirname "$0")/gpu_dispatch.sh"
mkdir -p "$out"
exec 9>"$out/.queue"
flock -n 9 || exit 2
test ! -s "$out/report.json" || exit 0
"$py" -m ecc_sid.beauty_joint "$out" --stage prepare --base "$base" --sid-alpha "${SID_ALPHA:-0.5}" --item-alpha "${ITEM_ALPHA:-0.5}"

wait_all() {
    local status=0 pid
    for pid in "$@"; do wait "$pid" || status=1; done
    return "$status"
}
pids=()
for v in sbert item; do
    if [[ ! -s "$out/${v}_2/test.json" || ! -s "$out/${v}_1/test.json" ]]; then
        gpu_job beauty_joint "$out" test --variant "$v" >>"$out/$v.test.log" 2>&1 &
        pids+=("$!")
    fi
done
wait_all "${pids[@]}"
gpu_job beauty_joint "$out" bench >>"$out/bench.log" 2>&1
"$py" -m ecc_sid.beauty_joint "$out" --stage audit
