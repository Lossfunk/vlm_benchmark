#!/usr/bin/env python
"""Complete the model/processor, reward, adapter reload, and eval smoke gate."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
from unsloth import FastVisionModel
import torch
from datasets import load_dataset
from peft import PeftModel
from safetensors import safe_open

from protocol import (
    MODEL_ID, TRAIN_DATASET, TRAIN_REVISION, VARIANTS,
    correctness_reward, eval_answer, eval_prompt, format_reward, image_rgb_512,
    model_and_processor, provenance, save_json, smoke_validation_dir,
)


def infer_one(model, processor, image, question: str, max_new_tokens: int = 2048) -> tuple[str, str, bool, bool, int]:
    messages = eval_prompt(question, image_rgb_512(image))
    inputs = processor.apply_chat_template(
        messages, tokenize=True, return_dict=True, return_tensors="pt",
        add_generation_prompt=True, enable_thinking=True,
    ).to(model.device)
    if "pixel_values" not in inputs or inputs["pixel_values"] is None:
        raise RuntimeError("Gemma processor did not produce pixel_values")
    input_length = inputs["input_ids"].shape[-1]
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                             use_cache=True, pad_token_id=processor.tokenizer.pad_token_id)
    raw = processor.decode(out[0][input_length:], skip_special_tokens=False)
    answer, closed, fallback = eval_answer(raw)
    return raw, answer, closed, fallback, input_length


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adapter", type=Path, required=True)
    p.add_argument("--output_dir", type=Path)
    args = p.parse_args()
    adapter = args.adapter.resolve()
    train_manifest = json.loads((adapter.parent / "manifest.json").read_text())
    if train_manifest.get("mode") != "smoke" or train_manifest.get("status") != "completed":
        raise RuntimeError("Adapter is not from a completed smoke run")
    if not train_manifest.get("changed_lora_tensors_after_step"):
        raise RuntimeError("Smoke training recorded no updated LoRA tensors")
    variant = train_manifest["variant"]
    use_vllm = train_manifest["training_config"]["generation_backend"] == "vllm_server"
    remote = train_manifest.get("vllm_server_environment", {}).get("remote_mode", False)
    if use_vllm and not train_manifest.get("post_training_vllm_sync_completed"):
        raise RuntimeError("Smoke training did not verify the updated vLLM weights")
    adapter_cfg = json.loads((adapter / "adapter_config.json").read_text())
    if adapter_cfg.get("base_model_name_or_path") != MODEL_ID:
        raise RuntimeError("Saved adapter base model mismatch")
    weights = adapter / "adapter_model.safetensors"
    with safe_open(weights, framework="pt", device="cpu") as file:
        keys = list(file.keys())
    if not keys or any("language_model" not in key or "lora_" not in key for key in keys):
        raise RuntimeError("Saved adapter contains missing or non-language LoRA weights")

    output = (args.output_dir or smoke_validation_dir(use_vllm, remote)).resolve()
    if (output / "manifest.json").exists() or (output / "example.json").exists():
        raise RuntimeError(f"Refusing to overwrite smoke validation: {output}")
    output.mkdir(parents=True, exist_ok=True)
    manifest = provenance(sys.argv, TRAIN_DATASET)
    critical = ["protocol.py", "train.py", "smoke_validate.py", "../rewards.py"]
    if use_vllm:
        critical += ["gemma_vllm_backend.py", "gemma_vllm_server.py", "gemma_vllm_worker.py", "vllm_weights.py", "remote_sync.py"]
    for script in critical:
        if train_manifest["code_sha256"].get(script) != manifest["code_sha256"].get(script):
            raise RuntimeError(f"Code changed since smoke training: {script}")
    manifest.update({"status": "starting", "adapter_path": str(adapter), "adapter_weight_tensors": len(keys)})
    save_json(output / "manifest.json", manifest)
    try:
        ds = load_dataset(TRAIN_DATASET, revision=TRAIN_REVISION, split="test")
        if len(ds) != 100:
            raise RuntimeError("Test dataset row count mismatch")
        row = ds[0]
        qcol, acol = VARIANTS[variant]
        model, processor = model_and_processor()
        FastVisionModel.for_inference(model)
        raw_base, answer_base, closed_base, fallback_base, tokens = infer_one(model, processor, row["image"], row[qcol])
        model = PeftModel.from_pretrained(model, str(adapter))
        FastVisionModel.for_inference(model)
        raw_adapter, answer_adapter, closed_adapter, fallback_adapter, _ = infer_one(model, processor, row["image"], row[qcol])
        example = {
            "dataset_row_index": 0, "id": str(row["id"]), "variant": variant,
            "final_question": str(row[qcol]), "ground_truth": str(row[acol]),
            "prompt_tokens": tokens,
            "base": {"raw_completion": raw_base, "model_answer": answer_base,
                     "think_closed": closed_base, "answer_fallback": fallback_base,
                     "format_reward": format_reward([raw_base])[0],
                     "correctness_reward": correctness_reward(None, [raw_base], [str(row[acol])])[0]},
            "adapter": {"raw_completion": raw_adapter, "model_answer": answer_adapter,
                        "think_closed": closed_adapter, "answer_fallback": fallback_adapter,
                        "format_reward": format_reward([raw_adapter])[0],
                        "correctness_reward": correctness_reward(None, [raw_adapter], [str(row[acol])])[0]},
        }
        save_json(output / "example.json", example)
        if not raw_base or not raw_adapter or not answer_base or not answer_adapter:
            raise RuntimeError("Empty smoke completion or extracted answer")
        manifest["status"] = "completed"
        manifest["raw_completion_fields_verified"] = True
        manifest["think_closed_fields_verified"] = True
    except Exception as error:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(error).__name__}: {error}"
        manifest["traceback"] = traceback.format_exc()
        raise
    finally:
        manifest["completed_at_epoch_seconds"] = time.time()
        save_json(output / "manifest.json", manifest)


if __name__ == "__main__":
    main()
