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
"$py" -m ecc_sid.beauty_depth "$out" --stage prepare --base "$base" --sid-alpha "${SID_ALPHA:-0}"
test ! -s "$out/report.json" || exit 0
pids=()
for depth in 1 3; do
    if [[ ! -s "$out/d$depth/sbert_2/test.json" || ! -s "$out/d$depth/sbert_1/test.json" ]]; then
        gpu_job beauty_depth "$out" test --depth "$depth" >>"$out/d$depth/test.log" 2>&1 &
        pids+=("$!")
    fi
done
status=0
for pid in "${pids[@]}"; do wait "$pid" || status=1; done
if (( status )); then exit 1; fi
if [[ ! -s "$out/d3/sbert_2/resources.json" ]]; then
    gpu_job beauty_depth "$out" bench >>"$out/bench.log" 2>&1
fi
"$py" -m ecc_sid.beauty_depth "$out" --stage audit
