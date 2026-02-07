#!/usr/bin/env bash
set -euo pipefail

# ---- paths ----
IMAGENET="${IMAGENET:-$HOME/datasets/imagenet_kaggle/extracted/ILSVRC/Data/CLS-LOC}"
OUTDIR="${OUTDIR:-$HOME/brecq_runs}"
BATCH="${BATCH:-64}"

# ---- seeds ----
START_SEED="${START_SEED:-1000}"
NUM_SEEDS="${NUM_SEEDS:-10}"   # runs seeds START_SEED ... START_SEED+NUM_SEEDS-1

mkdir -p "$OUTDIR"

# ---- safety checks ----
if [[ ! -d "$IMAGENET/train" || ! -d "$IMAGENET/val" ]]; then
  echo "ERROR: ImageNet path is wrong or missing train/val:"
  echo "  IMAGENET=$IMAGENET"
  echo "Expecting:"
  echo "  $IMAGENET/train and $IMAGENET/val"
  exit 1
fi

# ---- define the 24 (6 models x 4 bit settings) ----
MODELS=(resnet18 resnet50 mobilenetv2 regnetx_600m regnetx_3200m mnasnet)
BITS=("4 4" "2 4" "4 2" "2 2")

# ---- output summary csv (Excel can open it directly) ----
CSV="${OUTDIR}/results.csv"
if [[ ! -f "$CSV" ]]; then
  echo "tag,arch,w_bits,a_bits,seed,full_quant_acc,logfile" > "$CSV"
fi

# ---- function: check if a specific (arch, W/A, seed) already completed ----
is_done_run() {
  local tag="$1"   # e.g. resnet18_W2A2_seed1000
  local logfile="${OUTDIR}/${tag}.log"
  [[ -f "$logfile" ]] && grep -q "Full quantization" "$logfile"
}

# ---- function: extract final full-quant accuracy from log ----
extract_acc() {
  local logfile="$1"
  # matches: Full quantization (W2A2) accuracy: 41.95...
  awk -F': ' '/Full quantization/{acc=$2} END{if(acc!="") print acc; else print ""}' "$logfile"
}

# ---- reduce chance of 'Killed' / RAM OOM ----
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"
WORKERS="${WORKERS:-0}"     # 0 reduces RAM spikes from DataLoader
# If you still see OOM-kill, lower batch at runtime: BATCH=8 bash run_brecq_24.sh

# ---- main: run missing experiments for NUM_SEEDS seeds ----
for arch in "${MODELS[@]}"; do
  for ba in "${BITS[@]}"; do
    w=$(awk '{print $1}' <<<"$ba")
    a=$(awk '{print $2}' <<<"$ba")

    # activation quantization flag (needed when quantizing activations)
    ACT_FLAG="--act_quant"

    for i in $(seq 0 $((NUM_SEEDS-1))); do
      seed=$((START_SEED + i))
      tag="${arch}_W${w}A${a}_seed${seed}"
      log="${OUTDIR}/${tag}.log"

      # skip if already completed
      if is_done_run "$tag"; then
        echo "SKIP (done): $tag"
        continue
      fi

      echo "=== RUN: ${tag} ==="
      echo "Logging to: $log"

      python3 main_imagenet.py \
        --data_path "$IMAGENET" \
        --arch "$arch" \
        --batch_size "$BATCH" \
        --workers "$WORKERS" \
        --seed "$seed" \
        --n_bits_w "$w" \
        --n_bits_a "$a" \
        --channel_wise \
        $ACT_FLAG \
        --test_before_calibration \
        2>&1 | tee "$log"

      acc="$(extract_acc "$log")"
      echo "${tag},${arch},${w},${a},${seed},${acc},${log}" >> "$CSV"
      echo "Saved to CSV: $CSV"
    done
  done
done

echo "DONE. Results CSV: $CSV"
echo "Seed sweep: START_SEED=${START_SEED}, NUM_SEEDS=${NUM_SEEDS} => $(($START_SEED))..$((START_SEED+NUM_SEEDS-1))"
