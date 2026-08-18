#!/usr/bin/env bash
# Eval each GRPO LoRA adapter on its own variant's test questions → 4 JSONs
# (qwen3_5_4b_grpo_<variant>.json) in eval_results/. Adapters auto-resolve from
# HF (yobro4619/qwen3_5_4b_grpo_<variant>) first, then local outputs.
#
# Designed to run on ONE GPU, concurrently with run_base_evals.sh on a second
# GPU. The script does NOT pin a GPU itself — the launcher decides:
#   Slurm (one GPU per job, recommended):
#     sbatch --gres=gpu:1 --cpus-per-task=4 --mem=24G --time=16:00:00 \
#            --wrap "bash run_grpo_evals.sh --hf_token hf_XXX"
#   Direct pin:
#     CUDA_VISIBLE_DEVICES=2 bash run_grpo_evals.sh --hf_token hf_XXX
#
# Extra args are forwarded to every run (e.g. --hf_token, --max_new_tokens).
# A variant whose adapter isn't on HF / local yet (e.g. chat/direct still
# training) is logged and skipped so the others still run — re-run later to
# fill the gap.

set -uo pipefail

ENV_NAME="${ENV_NAME:-vlm_rl_grpo}"
VARIANTS=("base" "subques" "chat" "direct")
EXTRA_ARGS=("$@")

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"

cd "$(dirname "$0")"

for V in "${VARIANTS[@]}"; do
  echo "============================================================"
  echo "=== eval: mode=grpo variant=${V}"
  echo "============================================================"
  if ! python eval_post_training.py --mode grpo --variant "${V}" "${EXTRA_ARGS[@]}"; then
    echo "[run_grpo_evals] FAILED: variant=${V} (adapter missing? continuing)"
  fi
done

echo "[run_grpo_evals] grpo matrix complete — results in eval_results/"
