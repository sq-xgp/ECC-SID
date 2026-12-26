# Shared by the experiment queues. The child inherits the reservation until exit.
gpu_job() (
    local module=$1 dir=$2 side=$3 card free peak
    shift 3
    case "$module/$side/${dir##*/}" in
        rec_train/cloud/sbert|rec_train/cloud/sid) peak=56 ;;
        rec_train/cloud/item) peak=24 ;;
        rec_eval/cloud/item) peak=14 ;;
        rec_eval/cloud/*) peak=28 ;;
        */edge/*) peak=8 ;;
        compare_run/*|beauty_joint/*|beauty_depth/*) peak=36 ;;
        *) exit 2 ;;
    esac
    if [[ -s "$dir/../frozen.json" && "$side" == cloud ]]; then
        case "$module/${dir##*/}" in
            rec_train/sid) peak=60 ;;
            rec_train/item) peak=32 ;;
            rec_eval/sid) peak=40 ;;
            rec_eval/item) peak=22 ;;
        esac
    fi
    export ECC_SID_PEAK_MIB=$((peak*1024))
    local locks="$HOME/.cache/ecc-sid/gpu"
    mkdir -p "$locks"
    while true; do
        while read -r card free; do
            [[ -z "${GPUS:-}" || " $GPUS " == *" $card "* ]] || continue
            (( free >= ECC_SID_PEAK_MIB + 15360 )) || continue
            exec 8>"$locks/$card"
            flock -n 8 || continue
            free=$(nvidia-smi -i "$card" --query-gpu=memory.free --format=csv,noheader,nounits)
            if (( free >= ECC_SID_PEAK_MIB + 15360 )); then
                export CUDA_VISIBLE_DEVICES="$card"
                echo "${module#rec_} GPU $card $(date -u) freeMiB=$free peakGiB=$peak reserveGiB=15"
                if [[ "$module" == beauty_joint || "$module" == beauty_depth ]]; then
                    "$py" -u -m "ecc_sid.$module" "$dir" --qwen "$qwen" --stage "$side" "$@"
                elif [[ "$module" == compare_run ]]; then
                    "$py" -u -m ecc_sid.compare_run "$dir" --qwen "$qwen" --stage "$side"
                else
                    "$py" -u -m "ecc_sid.$module" "$dir" --qwen "$qwen" --kind "$side" "$@" >>"$dir/$side.$module.log" 2>&1
                fi
                exit
            fi
            flock -u 8
        done < <(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits | tr -d ',' | sort -k2,2nr -k1,1n)
        echo "waiting for GPU memory $(date -u)"
        sleep 15
    done
)
