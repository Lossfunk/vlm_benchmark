#!/usr/bin/env bash
# OOD eval — SPLIT B (2 of 5 configs): grpo_base, grpo_subques.
# Run on ONE GPU, alongside split A (base) and split C (grpo chat/direct) on two
# more GPUs. The 3 files together cover all 5 configs (base + 4 grpo) → 5 JSONs
# in ood_eval/results/.
#
# Split layout (1+2+2): A = base (solo, it's the ~1.6x slower config);
# B = grpo base+subques; C = grpo chat+direct — balances wall-clock across 3 GPUs.
#
# The script does NOT pin a GPU — the launcher decides:
#   sbatch --gres=gpu:1 --cpus-per-task=4 --mem=24G --time=10:00:00 \
#          --wrap "bash run_ood_evals_b.sh --hf_token hf_XXX"
#   CUDA_VISIBLE_DEVICES=1 bash run_ood_evals_b.sh --hf_token hf_XXX
#
# Extra args are forwarded to every run (e.g. --hf_token, --max_new_tokens).

set -uo pipefail

ENV_NAME="${ENV_NAME:-vlm_rl_grpo}"
CONFIGS=("grpo:base" "grpo:subques")   # "<mode>:<variant>"
EXTRA_ARGS=("$@")

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_NAME}"

cd "$(dirname "$0")"

for C in "${CONFIGS[@]}"; do
  MODE="${C%%:*}"
  VAR="${C#*:}"
  echo "============================================================"
  echo "=== OOD eval: mode=${MODE} variant=${VAR}"
  echo "============================================================"
  if [ "${MODE}" = "base_model" ]; then
    if ! python eval_ood.py --mode base_model "${EXTRA_ARGS[@]}"; then
      echo "[run_ood_evals_b] FAILED: base_model (continuing)"
    fi
  else
    if ! python eval_ood.py --mode grpo --variant "${VAR}" "${EXTRA_ARGS[@]}"; then
      echo "[run_ood_evals_b] FAILED: grpo ${VAR} (adapter missing? continuing)"
    fi
  fi
done

echo "[run_ood_evals_b] split B complete — results in ood_eval/results/"
