#!/usr/bin/env python
"""Reload a completed adapter against the pinned quantized Gemma model."""

from __future__ import annotations

import argparse
import json
import time
import traceback
from pathlib import Path

from unsloth import FastVisionModel  # must precede PEFT and Transformers
from peft import PeftModel
from safetensors import safe_open

from protocol import MODEL_ID, MODEL_REVISION, model_and_processor, save_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    adapter = args.adapter.resolve()
    output = args.output.resolve()
    if output.exists():
        raise RuntimeError(f"Refusing to overwrite adapter reload record: {output}")
    config = json.loads((adapter / "adapter_config.json").read_text())
    if config.get("base_model_name_or_path") != MODEL_ID:
        raise RuntimeError("Adapter base model does not match the pinned model")
    with safe_open(adapter / "adapter_model.safetensors", framework="pt", device="cpu") as weights:
        saved_keys = list(weights.keys())
    if len(saved_keys) != 530 or any("language_model" not in key or "lora_" not in key for key in saved_keys):
        raise RuntimeError(f"Expected 530 language LoRA weight tensors, found {len(saved_keys)}")
    record = {
        "status": "starting", "adapter_path": str(adapter),
        "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
        "saved_lora_weight_tensors": len(saved_keys),
        "started_at_epoch_seconds": time.time(),
    }
    save_json(output, record)
    try:
        model, _ = model_and_processor()
        FastVisionModel.for_inference(model)
        model = PeftModel.from_pretrained(model, str(adapter))
        FastVisionModel.for_inference(model)
        loaded = [name for name, _ in model.named_parameters() if "lora_" in name]
        if len(loaded) < len(saved_keys):
            raise RuntimeError(f"Only {len(loaded)} LoRA tensors are present after reload")
        record.update({"status": "completed", "loaded_lora_parameter_tensors": len(loaded)})
    except Exception as error:
        record.update({"status": "failed", "error": f"{type(error).__name__}: {error}",
                       "traceback": traceback.format_exc()})
        raise
    finally:
        record["completed_at_epoch_seconds"] = time.time()
        save_json(output, record)


if __name__ == "__main__":
    main()
