#!/usr/bin/env bash
# Full Kaggle pipeline for the Qwen3-1.7B GSM8K LoRA project.
# Run each numbered block in order, in a fresh Kaggle notebook
# with a T4 GPU attached. Stop at the first failure and record it.
#
# Block 0: setup. Upload this repo to the notebook or clone it,
# then run: bash kaggle/run_all.sh setup
# Block 1: smoke test. bash kaggle/run_all.sh smoke
# Block 2: base baselines. bash kaggle/run_all.sh baseline
# Block 3: final training. bash kaggle/run_all.sh train [seed]
# Block 4: checkpoint pick on the tune slice. bash kaggle/run_all.sh pick [run_dir]
# Block 5: locked final eval, run once. bash kaggle/run_all.sh eval
# Block 6: variance repeats. bash kaggle/run_all.sh variance
#
# Every block writes its logs under runs/ and outputs/. Keep them.
# Never edit the eval set or the tune slice from the notebook.
#
# Test set passes, named so nothing is hidden. The test set is
# used for: two pre-training base baselines (zero-shot and
# 4-shot), one locked greedy eval of the picked adapter (the
# reported number), and three seeded sampling variance passes.
# Each pass is logged separately. No pass is re-run to shop for
# a better score. Checkpoint selection uses the tune slice only.

set -euo pipefail
shopt -s nullglob
cd "$(dirname "$0")/.."

# Kaggle's system NCCL is too old for torch 2.11: it lacks
# ncclCommWindowRegister, so `import torch` fails even though
# the pip NCCL wheel is installed. Put the pip NCCL lib dir
# first on the loader path before any python step runs, so the
# newer libnccl wins over /lib/x86_64-linux-gnu/libnccl.so.2.
# No-op when the wheel is not installed (local CPU runs).
nccl_lib="$(python -c "import sysconfig; print(sysconfig.get_paths()['purelib'] + '/nvidia/nccl/lib')" 2>/dev/null || true)"
if [ -n "${nccl_lib:-}" ] && [ -d "$nccl_lib" ]; then
  export LD_LIBRARY_PATH="$nccl_lib:${LD_LIBRARY_PATH:-}"
fi

usage() {
  echo "usage: bash kaggle/run_all.sh <setup|smoke|baseline|train|pick|eval|variance> [seed|run_dir]"
  echo "  train takes an optional seed (default 42); each seed writes to its own run dir."
  echo "  pick takes an optional run dir (default runs/run_seed42)."
  echo "  eval and variance read ADAPTER, default runs/picked_adapter."
  exit 1
}

step="${1:-}"
if [ -z "$step" ]; then
  usage
fi

seed="${2:-42}"
run_dir="runs/run_seed${seed}"
adapter="${ADAPTER:-runs/picked_adapter}"

case "$step" in
  setup)
    pip install -q -r requirements.txt
    python src/prepare_data.py --data-dir data
    python -m unittest discover tests
    ;;
  smoke)
    python kaggle/smoke_test.py
    ;;
  baseline)
    python src/evaluate.py --mode base --few-shot 0 --output-dir outputs/base_zero_shot_test
    python src/evaluate.py --mode base --few-shot 4 --output-dir outputs/base_4shot_test
    python src/evaluate.py --mode base --few-shot 0 --eval-file data/tune.jsonl --output-dir outputs/base_zero_shot_tune
    python src/evaluate.py --mode base --few-shot 4 --eval-file data/tune.jsonl --output-dir outputs/base_4shot_tune
    ;;
  train)
    python src/train.py --config configs/train_config.yaml \
      --seed "$seed" --output-dir "$run_dir" \
      ${RESUME:+--resume-from-checkpoint "$RESUME"}
    ;;
  pick)
    pick_dir="${2:-runs/run_seed42}"
    export PICK_DIR="$pick_dir"
    # Clear stale pick outputs first, so a second pick for a
    # different run dir can never read old metrics.
    rm -rf outputs/pick_checkpoint-*
    checkpoints=("$pick_dir"/checkpoint-*)
    if [ "${#checkpoints[@]}" -eq 0 ]; then
      echo "no checkpoints found in $pick_dir; run the train step first"
      exit 1
    fi
    # Evaluate each epoch checkpoint on the 200-problem tune slice.
    # The best tune score picks the adapter. The test set is not
    # touched in this step. Ties keep the earliest checkpoint
    # (strict greater-than comparison).
    for ckpt in "${checkpoints[@]}"; do
      name=$(basename "$ckpt")
      python src/evaluate.py --mode adapter --adapter "$ckpt" \
        --eval-file data/tune.jsonl --output-dir "outputs/pick_${name}"
    done
    python - <<'PY'
import glob
import json
import os
import re
import shutil

pick_dir = os.environ["PICK_DIR"]
metrics_files = sorted(
    glob.glob("outputs/pick_checkpoint-*/metrics.json"),
    key=lambda p: int(re.search(r"checkpoint-(\d+)", p).group(1)),
)
if not metrics_files:
    raise SystemExit("no pick metrics found; the pick evals did not run")
best_path = None
best_acc = -1.0
for path in metrics_files:
    acc = json.load(open(path))["accuracy"]
    print(path, "tune accuracy:", round(acc, 4))
    if acc > best_acc:
        best_acc = acc
        best_path = path
checkpoint_name = os.path.basename(os.path.dirname(best_path)).replace("pick_", "")
checkpoint = os.path.join(pick_dir, checkpoint_name)
if not os.path.isdir(checkpoint):
    raise SystemExit(f"picked checkpoint dir not found: {checkpoint}")
picked = "runs/picked_adapter"
if os.path.exists(picked):
    shutil.rmtree(picked)
os.makedirs(picked)
copied = []
for name in ("adapter_model.safetensors", "adapter_model.bin", "adapter_config.json"):
    src = os.path.join(checkpoint, name)
    if os.path.exists(src):
        shutil.copy2(src, os.path.join(picked, name))
        copied.append(name)
if not any(n.startswith("adapter_model.") for n in copied):
    shutil.rmtree(picked)
    raise SystemExit(f"no adapter weights found in {checkpoint}; nothing copied")
record = {
    "picked_checkpoint": checkpoint,
    "tune_accuracy": best_acc,
    "pick_metrics": best_path,
}
with open(os.path.join(picked, "picked.json"), "w", encoding="utf-8") as handle:
    json.dump(record, handle, indent=2)
print("PICKED:", checkpoint, "tune accuracy:", round(best_acc, 4))
print("adapter copied to runs/picked_adapter")
PY
    ;;
  eval)
    # Locked final eval. Run once on the 1,319-problem test set.
    # ADAPTER defaults to runs/picked_adapter. The lock refuses
    # a second run unless EVAL_FORCE=1, and the override is
    # recorded in the lock file when it happens.
    if [ ! -d "$adapter" ]; then
      echo "adapter not found: $adapter; run the pick step first or set ADAPTER"
      exit 1
    fi
    if [ -f outputs/eval_final/metrics.json ] && [ "${EVAL_FORCE:-0}" != "1" ]; then
      echo "locked eval already ran (outputs/eval_final/metrics.json exists)"
      echo "re-running it is not allowed; set EVAL_FORCE=1 only with a logged reason"
      exit 1
    fi
    # Remember whether a previous result existed, so the lock
    # file only calls it a forced rerun when one really happened.
    if [ -f outputs/eval_final/metrics.json ]; then
      eval_had_previous=1
    else
      eval_had_previous=0
    fi
    python src/evaluate.py --mode adapter --adapter "$adapter" --output-dir outputs/eval_final
    EVAL_HAD_PREVIOUS="$eval_had_previous" python - <<'PY'
import datetime
import json
import os

lock = {
    "locked_eval": True,
    "forced_rerun": os.environ.get("EVAL_FORCE") == "1"
    and os.environ.get("EVAL_HAD_PREVIOUS") == "1",
    "finished_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
}
with open("outputs/eval_final/eval_lock.json", "w", encoding="utf-8") as handle:
    json.dump(lock, handle, indent=2)
print("locked eval recorded in outputs/eval_final/eval_lock.json")
PY
    ;;
  variance)
    # Three seeded sampling passes on the test set with the picked
    # adapter. Temperature 0.7. This measures decoding variance.
    # It is not a retraining repeat. Training-seed repeats need
    # three full train runs; do those only if quota allows.
    if [ ! -d "$adapter" ]; then
      echo "adapter not found: $adapter; run the pick step first or set ADAPTER"
      exit 1
    fi
    for s in 1 2 3; do
      python src/evaluate.py --mode adapter --adapter "$adapter" \
        --temperature 0.7 --seed "$s" --output-dir "outputs/variance_seed${s}"
    done
    ;;
  *)
    usage
    ;;
esac
