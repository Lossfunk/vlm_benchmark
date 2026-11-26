"""Pinned Gemma extension of the vlm_benchmark GRPO protocol.

The benchmark repository is authoritative. Keep architecture-specific behavior
here so its Qwen path stays unchanged.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BENCHMARK = ROOT.parents[1]
OUTPUTS = ROOT / "outputs"
sys.path.insert(0, str(ROOT.parent))

MODEL_ID = "unsloth/gemma-4-26B-A4B-it"
MODEL_REVISION = "60941ad6341d0b7af91277ff25c4175f08b56819"
TRAIN_DATASET = "yobro4619/final_common_train"
TRAIN_REVISION = "4e9742593fa8f7f9e17615a8d856e49458f4bd11"
OOD_DATASET = "yobro4619/vlm_ood_eval"
OOD_REVISION = "668b1addba7b5e2a526b9c5c856350146030fa77"
HF_NAMESPACE = os.environ.get("GEMMA_HF_NAMESPACE", "yobro4619")
VARIANTS = {
    "base": ("final_question_base", "ground_truth_base"),
    "subques": ("final_question_subques", "ground_truth_subques"),
    "chat": ("final_question_chat", "ground_truth_chat"),
    "direct": ("final_question_direct", "ground_truth_direct"),
}


def hub_repo_id(variant: str) -> str:
    if variant not in VARIANTS:
        raise ValueError(f"Unknown GRPO condition: {variant}")
    return f"{HF_NAMESPACE}/gemma4_26b_a4b_grpo_{variant}"
IMAGE_SIZE = (512, 512)
MAX_SEQ_LENGTH = 8192
CHECKPOINT_INTERVAL = 50
REQUIRED_CHECKPOINT_STEPS = (*range(CHECKPOINT_INTERVAL, 660, CHECKPOINT_INTERVAL), 660)
THOUGHT_CLOSE = "<channel|>"
SPECIAL_ENDS = ("<turn|>", "<eos>", "<pad>", "<|im_end|>", "<|endoftext|>")

def smoke_validation_dir(use_vllm: bool, remote: bool) -> Path:
    suffix = "_vllm_remote" if use_vllm and remote else "_vllm" if use_vllm else ""
    return OUTPUTS / f"smoke_validation{suffix}"


from rewards import _norm, _parse_num, _trailing_number  # noqa: E402; original scoring
SYSTEM_PROMPT = (
    "You are an advanced Visual Question Answering (VQA) system with deep "
    "expertise in analyzing images.\n"
    "Your task is to carefully examine the given image and answer the question "
    "as accurately, clearly, and\nconcisely as possible.\n\n"
    "1. **Uncertainty Handling**: If the image does not contain enough "
    "information to answer confidently,\n"
    "   state that clearly instead of making unsupported guesses.\n"
    "2. **Answer Format**: Provide the most direct and precise answer possible. "
    "Use complete sentences if\n"
    "   explanation is needed, otherwise give a short factual answer. Round off "
    "numerical answers to two decimal places."
)


def image_rgb_512(image):
    return image.convert("RGB").resize(IMAGE_SIZE)


def train_prompt(question: object) -> list[dict]:
    # No VQA system instruction. Gemma's enable_thinking template adds only a
    # control-token system turn, approved as an architecture-specific necessity.
    return [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": str(question)}]}]


def eval_prompt(question: object, image) -> list[dict]:
    return [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": str(question)}]},
    ]


def completion_text(completion) -> str:
    if isinstance(completion, list):
        return completion[0].get("content", "") if completion else ""
    return completion or ""


def final_answer(raw: str) -> str:
    """Original post-think extraction, with Gemma's native close delimiter."""
    pos = raw.rfind(THOUGHT_CLOSE)
    if pos < 0:
        return ""
    tail = raw[pos + len(THOUGHT_CLOSE):]
    for token in SPECIAL_ENDS:
        tail = tail.replace(token, "")
    return tail.strip()


def eval_answer(raw: str) -> tuple[str, bool, bool]:
    """Keep the benchmark's lenient no-close fallback and expose its use."""
    closed = THOUGHT_CLOSE in raw
    answer = final_answer(raw)
    fallback = not closed or not answer
    if fallback:
        answer = raw
    for token in (*SPECIAL_ENDS, "<|channel>thought", THOUGHT_CLOSE, "<|think|>"):
        answer = answer.replace(token, "")
    return answer.strip(), closed, fallback


def format_reward(completions, **_) -> list[float]:
    return [0.3 if completion_text(c).count(THOUGHT_CLOSE) == 1 and final_answer(completion_text(c)) else 0.0 for c in completions]


def correctness_reward(prompts, completions, answer, **_) -> list[float]:
    """The benchmark's exact/numeric/trailing-number rule; only the delimiter changes."""
    scores = []
    for comp, gt in zip(completions, answer):
        pred_raw = final_answer(completion_text(comp))
        if not pred_raw:
            scores.append(0.0)
            continue
        pred, truth = _norm(pred_raw), _norm(gt or "")
        if not pred or not truth:
            scores.append(0.0)
            continue
        truth_num = _parse_num(truth)
        if truth_num is not None:
            pred_num = _parse_num(pred)
            if pred_num is None:
                pred_num = _trailing_number(pred)
            if pred_num is None:
                scores.append(0.0)
            else:
                rel = abs(pred_num - truth_num) / max(abs(truth_num), 1e-6)
                scores.append(0.7 if rel < 1e-3 else 0.0)
        else:
            scores.append(0.7 if pred == truth else 0.0)
    return scores


def model_and_processor():
    # Import Unsloth first in entrypoints; import here permits standalone use.
    from unsloth import FastVisionModel
    model, processor = FastVisionModel.from_pretrained(
        model_name=MODEL_ID,
        revision=MODEL_REVISION,
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=True,
        fast_inference=False,
        device_map="auto",
        use_exact_model_name=True,
    )
    return model, processor


def patch_gemma4_training_multimodal_inputs(processor, rendered_prompt: str, image) -> dict:
    """Restore Gemma fields dropped by the installed TRL/Unsloth GRPO path.

    All experiment images are explicitly resized to the same 512x512 geometry.
    Gemma4Processor's image positions depend only on that geometry. We verify
    the processor's token-type semantics, then derive token types from input_ids
    and use its exact position tensor for the training forward pass. Calls that
    already carry these fields (normal generation/evaluation) are unchanged.
    """
    import torch
    from transformers.models.gemma4.modeling_gemma4 import Gemma4Model

    probe = processor(
        text=[rendered_prompt], images=[[image]], return_tensors="pt",
        add_special_tokens=False,
    )
    positions = probe.get("image_position_ids")
    if positions is None or positions.ndim != 3 or positions.shape[0] != 1:
        raise RuntimeError("Gemma processor did not provide one image-position tensor")
    image_id = processor.image_token_id
    derived_types = (probe["input_ids"] == image_id).long()
    if not torch.equal(derived_types, probe["mm_token_type_ids"]):
        raise RuntimeError("Gemma multimodal token types cannot be reconstructed from image tokens")
    position_template = positions.detach().cpu().clone()
    if getattr(Gemma4Model, "_gemma_grpo_mm_fields_patched", False):
        raise RuntimeError("Gemma training multimodal patch already installed with unknown geometry")
    original_forward = Gemma4Model.forward

    def forward_with_multimodal_fields(self, *args, **kwargs):
        input_ids = kwargs.get("input_ids")
        if input_ids is None and args:
            input_ids = args[0]
        if kwargs.get("mm_token_type_ids") is None and input_ids is not None:
            kwargs["mm_token_type_ids"] = (input_ids == image_id).long()
        pixel_values = kwargs.get("pixel_values")
        if pixel_values is not None and kwargs.get("image_position_ids") is None:
            if pixel_values.ndim != 3 or pixel_values.shape[1] != position_template.shape[1]:
                raise RuntimeError(
                    f"Unexpected Gemma image geometry {tuple(pixel_values.shape)}; "
                    f"expected {position_template.shape[1]} patches"
                )
            kwargs["image_position_ids"] = position_template.to(pixel_values.device).expand(
                pixel_values.shape[0], -1, -1
            )
        return original_forward(self, *args, **kwargs)

    Gemma4Model.forward = forward_with_multimodal_fields
    Gemma4Model._gemma_grpo_mm_fields_patched = True
    return {
        "patch_name": "gemma4_restore_mm_token_type_ids_and_image_position_ids",
        "image_position_ids_shape": list(position_template.shape),
        "image_token_id": int(image_id),
        "verified_mm_types_equal_image_token_mask": True,
    }


def audit_trainable(model) -> dict:
    """Fail closed if anything outside language-side LoRA is trainable."""
    trainable = [(n, p.numel()) for n, p in model.named_parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError("No trainable LoRA parameters were selected")
    bad = [n for n, _ in trainable if "language_model" not in n or "lora_" not in n]
    if bad:
        raise RuntimeError(f"Unintended trainable parameters: {bad[:20]}")
    vision_trainable = [(n, p.numel()) for n, p in model.named_parameters()
                        if ("vision_tower" in n or "embed_vision" in n) and p.requires_grad]
    if vision_trainable:
        raise RuntimeError(f"Vision parameters are trainable: {vision_trainable[:20]}")
    cfg = model.peft_config[model.active_adapter]
    return {
        "trainable_parameter_count": sum(size for _, size in trainable),
        "trainable_tensors": [{"name": n, "count": size} for n, size in trainable],
        "target_modules": str(cfg.target_modules),
        "target_parameters": sorted(cfg.target_parameters) if cfg.target_parameters else [],
        "vision_trainable_parameter_count": 0,
    }


def parameter_storage_audit(model) -> dict:
    """Measure actual resident parameter storage, especially MoE experts."""
    import bitsandbytes as bnb

    by_dtype = {}
    experts = {}
    expert_4bit_names = []
    expert_unquantized_names = []
    total_bytes = 0
    for name, param in model.named_parameters():
        size = param.numel() * param.element_size()
        total_bytes += size
        dtype = str(param.dtype)
        by_dtype[dtype] = by_dtype.get(dtype, 0) + size
        # LoRA matrices are floating point by design; audit only expert base weights.
        if ".experts." in name and name.endswith((".gate_up_proj", ".down_proj")):
            entry = experts.setdefault(dtype, {"parameter_count": 0, "storage_bytes": 0})
            entry["parameter_count"] += param.numel()
            entry["storage_bytes"] += size
            if isinstance(param, bnb.nn.Params4bit) and param.quant_state is not None:
                expert_4bit_names.append(name)
            else:
                expert_unquantized_names.append(name)
    return {"total_storage_bytes": total_bytes, "storage_bytes_by_dtype": by_dtype,
            "expert_parameters_by_dtype": experts,
            "expert_4bit_tensor_names": expert_4bit_names,
            "expert_unquantized_tensor_names": expert_unquantized_names}


def _capture(command: list[str]) -> str | None:
    try:
        return subprocess.check_output(command, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def provenance(command: list[str], dataset: str | None = None) -> dict:
    import importlib.metadata as metadata

    packages = {}
    for name in ("torch", "transformers", "trl", "unsloth", "unsloth_zoo", "peft", "bitsandbytes", "datasets", "vllm", "flash-attn"):
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    gpu = _capture(["nvidia-smi", "--query-gpu=index,name,memory.total,compute_cap,driver_version", "--format=csv,noheader"])
    files = sorted(ROOT.glob("*.py"))
    code_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    code_hashes["../rewards.py"] = hashlib.sha256((ROOT.parent / "rewards.py").read_bytes()).hexdigest()
    return {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "dataset_id": dataset,
        "dataset_revision": TRAIN_REVISION if dataset == TRAIN_DATASET else OOD_REVISION if dataset == OOD_DATASET else None,
        "benchmark_git_commit": _capture(["git", "-C", str(BENCHMARK), "rev-parse", "HEAD"]),
        "benchmark_git_status": _capture(["git", "-C", str(BENCHMARK), "status", "--short"]),
        "code_sha256": code_hashes,
        "python": sys.version,
        "platform": platform.platform(),
        "packages": packages,
        "gpus": gpu.splitlines() if gpu else [],
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cuda_device_order": os.environ.get("CUDA_DEVICE_ORDER"),
        "cuda_toolkit": _capture(["nvcc", "--version"]),
        "command": [sys.executable] + ["<redacted>" if re.match(r"^hf_[A-Za-z0-9]+$", x) else x for x in command],
    }


def save_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, suffix=".tmp", delete=False) as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        temp = Path(f.name)
    os.replace(temp, path)
