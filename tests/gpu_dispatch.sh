#!/usr/bin/env bash
# Use only simulated hardware and processes in an isolated HOME.
set -euo pipefail
source "$(dirname "$0")/../ecc_sid/gpu_dispatch.sh"
export HOME=$(mktemp -d)
trap 'rm -rf "$HOME"' EXIT
qwen=fixture
mkdir "$HOME/sbert" "$HOME/item"
py=record_choice
record_choice() { echo "$CUDA_VISIBLE_DEVICES $ECC_SID_PEAK_MIB"; }
nvidia-smi() {
    if [[ "$1" != "-i" ]]; then
        [[ $1 == --query-gpu=index,memory.free ]]
        printf "0, 80800\n1, 79900\n2, 72704\n3, 23552\n"
    else
        case "$2" in
            0) echo 72703 ;; # another process grew after discovery
            1) echo 79900 ;;
            2) echo 72704 ;; # exactly 56+15 GiB
            3) echo 23552 ;;
        esac
    fi
}
sleep() { exit 88; }
mkdir -p "$HOME/.cache/ecc-sid/gpu"
exec 7>"$HOME/.cache/ecc-sid/gpu/1"
flock 7
gpu_job rec_train "$HOME/sbert" cloud
grep -qx '2 57344' "$HOME/sbert/cloud.rec_train.log"
GPUS=3 gpu_job rec_eval "$HOME/item" edge
grep -qx '3 8192' "$HOME/item/edge.rec_eval.log"
if GPUS=3 gpu_job rec_train "$HOME/item" cloud; then exit 1; else test "$?" = 88; fi
test ! -f "$HOME/item/cloud.rec_train.log"
