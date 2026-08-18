#!/usr/bin/env bash
# One-shot creation of the `vlm_rl_grpo` conda env for Unsloth GRPO training.
# Mirrors the install recipe from Qwen3_5_(4B)_Vision_GRPO.ipynb cells 4-5,
# with the install order corrected so vllm doesn't silently upgrade torch and
# break xformers/causal-conv1d binaries (the original recipe pinned torch==2.8
# then installed vllm, which forced torch->2.10 and broke every C++ ext).
#
# Verified working pins (post-repair, May 2026):
#   torch 2.10.0+cu128, xformers 0.0.35, transformers 5.5.4, trl 0.22.2,
#   unsloth 2026.4.5, vllm 0.19.0, causal-conv1d 1.6.0 (rebuilt against
#   torch 2.10), flash-linear-attention 0.4.2.
#
# The existing `vlm_rl` env has transformers 4.57.3 (no qwen3_5 support) and
# a broken vllm, so we need a dedicated env.

set -euo pipefail

ENV_NAME="vlm_rl_grpo"
PY_BIN=""

source "$(conda info --base)/etc/profile.d/conda.sh"

if conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
  echo "[env_setup] conda env '${ENV_NAME}' already exists — reusing"
else
  conda create -y -n "${ENV_NAME}" python=3.11
fi
conda activate "${ENV_NAME}"
PY_BIN="$(which python)"
echo "[env_setup] using python: ${PY_BIN}"

pip install --upgrade uv

# 1) vLLM first — it dictates the torch version. We let it pick (currently
# torch 2.10.0+cu128). Pinning torch BEFORE vllm caused vllm to silently
# upgrade torch and orphan xformers/causal-conv1d binaries built against the
# old torch.
uv pip install vllm

# 2) Core extras that need to MATCH whatever torch vllm picked.
# - xformers: latest wheel auto-resolves against installed torch.
# - bitsandbytes / triton / torchvision: installed automatically by torch deps,
#   but pin explicitly to fail loud if they drift.
uv pip install \
    triton torchvision bitsandbytes xformers numpy pillow

# 3) Unsloth + zoo. `unsloth[base]` carries the patched Trainer subclasses
# we cache in unsloth_compiled_cache/ at runtime.
uv pip install \
    "unsloth_zoo[base] @ git+https://github.com/unslothai/unsloth-zoo" \
    "unsloth[base] @ git+https://github.com/unslothai/unsloth"

# 4) Pinned tokenizers/trl/unsloth (matches notebook cell 4)
uv pip install --upgrade --no-deps tokenizers trl==0.22.2 unsloth unsloth_zoo

# 5) Transformers — must be >= 5.2 for qwen3_5 model type. 5.5.4 verified.
uv pip install "transformers>=5.2,<6"

# 6) Flash-linear-attention (importable as `fla`) — qwen3_5 dep.
uv pip install --no-build-isolation flash-linear-attention

# 7) causal-conv1d MUST be compiled against the current torch. Pre-built
# wheels for older torch versions silently install but crash with
# "undefined symbol" at import time. --no-build-isolation lets it use the
# env's torch. Build wheel is ~250MB, takes ~3-5 min on a CPU.
uv pip install --no-cache-dir --no-build-isolation causal-conv1d==1.6.0

# 8) flash-attn 2.8.3 — built from source for sm_86 (A6000) + sm_120 (Blackwell).
# Upstream setup.py only emits gencode flags for sm_80/90/100/120 (no sm_86 branch);
# CUDA binary compat is PTX-only across minor versions, so an unpatched sm_80 build
# would crash at runtime on A6000. We patch setup.py to add an "if 86 in cuda_archs"
# branch, then build with FLASH_ATTN_CUDA_ARCHS="86;120" to skip archs we don't own.
# Build is heavy: ~45 min wall, ~10GB tmp, .whl is ~123MB.
if ! "${PY_BIN}" -c "import flash_attn" 2>/dev/null; then
  echo "[env_setup] building flash-attn 2.8.3 from source (sm_86 + sm_120, ~45min)..."
  FLASH_SRC="${TMPDIR:-/tmp}/flash_attn_2_8_3_src"
  rm -rf "${FLASH_SRC}"
  uv pip download flash-attn==2.8.3 --no-deps --no-binary=:all: --dest "${FLASH_SRC}"
  TARBALL=$(ls "${FLASH_SRC}"/flash_attn-2.8.3*.tar.gz)
  tar -xzf "${TARBALL}" -C "${FLASH_SRC}"
  SRC_DIR=$(ls -d "${FLASH_SRC}"/flash_attn-2.8.3*/ | grep -v '\.tar\.gz' | head -1)
  # Idempotent patch: insert sm_86 + sm_89 branches after the sm_80 branch
  "${PY_BIN}" - "${SRC_DIR}/setup.py" <<'PATCH'
import sys, pathlib
p = pathlib.Path(sys.argv[1])
src = p.read_text()
needle = '''    if "80" in cuda_archs():
        cc_flag.append("-gencode")
        cc_flag.append("arch=compute_80,code=sm_80")
    if CUDA_HOME is not None:'''
add = '''    if "80" in cuda_archs():
        cc_flag.append("-gencode")
        cc_flag.append("arch=compute_80,code=sm_80")
    if "86" in cuda_archs():
        cc_flag.append("-gencode")
        cc_flag.append("arch=compute_86,code=sm_86")
    if "89" in cuda_archs():
        cc_flag.append("-gencode")
        cc_flag.append("arch=compute_89,code=sm_89")
    if CUDA_HOME is not None:'''
if 'if "86" in cuda_archs():' not in src and needle in src:
    p.write_text(src.replace(needle, add))
    print(f"[env_setup] patched {p}")
else:
    print(f"[env_setup] {p} already patched or layout changed")
PATCH
  FLASH_ATTN_CUDA_ARCHS="86;120" \
  TORCH_CUDA_ARCH_LIST="8.6;12.0" \
  MAX_JOBS=4 \
  NVCC_THREADS=2 \
  "${PY_BIN}" -m pip install "${SRC_DIR}" --no-build-isolation --no-cache-dir
else
  echo "[env_setup] flash-attn already installed, skipping build"
fi

# 9) Experiment tracking (run `wandb login` once after install)
uv pip install wandb

# Sanity check — every import path used by grpo_train.py / rewards.py
"${PY_BIN}" - <<'PY'
import warnings; warnings.filterwarnings('ignore')
import torch
print(f"torch:        {torch.__version__}  CUDA={torch.cuda.is_available()}  GPUs={torch.cuda.device_count()}")
import xformers, xformers.ops
print(f"xformers:     {xformers.__version__}  (C++/CUDA loaded)")
import causal_conv1d
print(f"causal_conv1d: {causal_conv1d.__version__}")
import flash_attn, flash_attn_2_cuda  # noqa: F401
print(f"flash_attn:   {flash_attn.__version__}  (CUDA ext loaded)")
import unsloth
from unsloth import FastVisionModel  # noqa: F401
print(f"unsloth:      {unsloth.__version__}")
import transformers, trl
print(f"transformers: {transformers.__version__}")
print(f"trl:          {trl.__version__}")
from transformers.utils.import_utils import is_flash_attn_2_available
print(f"flash_attn_2_available: {is_flash_attn_2_available()}")
from transformers import AutoConfig
AutoConfig.for_model("qwen3_5")
print("qwen3_5 model_type: supported")
import vllm
print(f"vllm:         {vllm.__version__}")
PY

echo "[env_setup] done."
echo ""
echo "Activate with:"
echo "  conda activate ${ENV_NAME}"
echo "Or invoke directly without activating:"
echo "  ${PY_BIN} grpo_train.py --variant base"
