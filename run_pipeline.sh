#!/usr/bin/env bash
# Train one variant, score it, diff it against the frozen baseline.
#
#   ./run_pipeline.sh v1.1 --oversample-maybe 3
#
# Everything after the run name is forwarded to train.py, so a variant is just a
# name plus the flags that make it different. Training and eval sit in separate
# venvs and each wants the whole GPU, so they run back to back, never at once.
set -euo pipefail

cd "$(dirname "$0")"

RUN=${1:?usage: run_pipeline.sh <run-name> [train args...]}
shift

export HF_HOME=/mount/hdd0/bioreasoner/hf
export TOKENIZERS_PARALLELISM=false

MODEL="Qwen/Qwen2.5-7B-Instruct"
ADAPTER="weights/$RUN"
SCORES="results/$RUN.json"
BASELINE="results/base.json"

mkdir -p logs results weights

step() { echo; echo "===== $* ===== $(date '+%F %T')"; }

step "train $RUN"
.venv-train/bin/python train.py --model "$MODEL" --out-dir "$ADAPTER" "$@"

step "evaluate $RUN"
.venv-eval/bin/python eval.py --model "$MODEL" --lora "$ADAPTER" --out "$SCORES"

step "compare against baseline"
.venv-eval/bin/python compare.py --base "$BASELINE" --other "$SCORES" \
    | tee "results/$RUN.compare.txt"

step "done"
