#!/usr/bin/env bash
# Eval the UNTRAINED base Qwen3.5-4B (no adapter) on all 4 variants' test
# questions → 4 JSONs (qwen3_5_4b_base_<variant>.json) in eval_results/.
#
# Designed to run on ONE GPU, concurrently with run_grpo_evals.sh on a second
# GPU. The script does NOT pin a GPU itself — the launcher decides:
#   Slurm (one GPU per job, recommended):
#     sbatch --gres=gpu:1 --cpus-per-task=4 --mem=24G --time=16:00:00 \
#            --wrap "bash run_base_evals.sh --hf_token hf_XXX"
#   Direct pin:
#     CUDA_VISIBLE_DEVICES=0 bash run_base_evals.sh --hf_token hf_XXX
#
# Extra args are forwarded to every run (e.g. --hf_token, --max_new_tokens).
# Per-run failures are logged and skipped so the remaining variants still run.

set -uo pipefail

ENV_NAME="${ENV_NAME:-vlm_rl_grpo}"
VARIANTS=("base" "subques" "chat" "direct")
EXTRA_ARGS=("$@")

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"

cd "$(dirname "$0")"

for V in "${VARIANTS[@]}"; do
  echo "============================================================"
  echo "=== eval: mode=base_model variant=${V}"
  echo "============================================================"
  if ! python eval_post_training.py --mode base_model --variant "${V}" "${EXTRA_ARGS[@]}"; then
    echo "[run_base_evals] FAILED: variant=${V} (continuing)"
  fi
done

echo "[run_base_evals] base-model matrix complete — results in eval_results/"
