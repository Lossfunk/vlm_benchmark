#!/usr/bin/env python
"""Publish one completed Gemma GRPO LoRA adapter at an immutable Hub revision."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download
from peft import PeftConfig

from protocol import (
    ROOT, OUTPUTS, MODEL_ID, MODEL_REVISION, TRAIN_DATASET, TRAIN_REVISION,
    VARIANTS, REQUIRED_CHECKPOINT_STEPS, hub_repo_id, provenance, save_json,
)


def validate_finished_run(variant: str) -> tuple[Path, dict]:
    run = (OUTPUTS / "runs" / variant).resolve()
    manifest_path = run / "manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError(f"Training manifest missing: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    required = {
        "status": "completed", "mode": "full", "variant": variant,
        "model_id": MODEL_ID, "model_revision": MODEL_REVISION,
        "dataset_id": TRAIN_DATASET, "dataset_revision": TRAIN_REVISION,
        "train_rows": 440, "global_step": 660,
    }
    for key, expected in required.items():
        if manifest.get(key) != expected:
            raise RuntimeError(f"Cannot publish: {key}={manifest.get(key)!r}, expected {expected!r}")
    if (manifest.get("completed_epochs") or 0) < 2.999:
        raise RuntimeError("Cannot publish before three complete epochs")
    checkpoints = [run / "checkpoints" / f"checkpoint-{step}" for step in REQUIRED_CHECKPOINT_STEPS]
    if manifest.get("checkpoint_paths") != [str(path) for path in checkpoints] or any(
        not (path / "trainer_state.json").is_file() for path in checkpoints
    ):
        raise RuntimeError(
            f"Cannot publish without checkpoints at steps {REQUIRED_CHECKPOINT_STEPS}"
        )
    audit = manifest.get("lora_audit", {})
    if audit.get("vision_trainable_parameter_count") != 0 or audit.get("trainable_parameter_count", 0) <= 0:
        raise RuntimeError("Vision freeze and LoRA audit are incomplete")
    batch = manifest.get("resolved_grpo_batch_config", {})
    if batch != {"per_device_train_batch_size": 8, "gradient_accumulation_steps": 2,
                 "num_generations": 8, "generation_batch_size": 16, "steps_per_generation": 2}:
        raise RuntimeError(f"Run used an unexpected GRPO batch: {batch}")
    adapter = run / "final_adapter"
    if manifest.get("adapter_path") != str(adapter.resolve()):
        raise RuntimeError("Run manifest points to another adapter")
    for filename in ("adapter_config.json", "adapter_model.safetensors", "processor_config.json",
                     "tokenizer_config.json", "chat_template.jinja"):
        if not (adapter / filename).is_file():
            raise RuntimeError(f"Saved adapter/processor is incomplete: {filename}")
    config = PeftConfig.from_pretrained(str(adapter))
    if config.base_model_name_or_path != MODEL_ID:
        raise RuntimeError(f"Adapter base model mismatch: {config.base_model_name_or_path}")
    return adapter, manifest


def model_card(variant: str, manifest: dict) -> str:
    return f"""---
base_model: {MODEL_ID}
library_name: peft
pipeline_tag: image-text-to-text
tags:
- grpo
- gemma4
- vision-language-model
---

# Gemma 4 26B A4B GRPO {variant} adapter

Final LoRA adapter for the **{variant}** condition of the VLM benchmark extension.
This repository contains adapter and processor files, not the full base model.
Load the base model `{MODEL_ID}` at revision `{MODEL_REVISION}`, then attach
this adapter with PEFT. Evaluation uses the same condition's 100-row test split;
the same adapter is also evaluated on the separate 200-row OOD dataset.

Training dataset: `{TRAIN_DATASET}` at revision `{TRAIN_REVISION}` (440 train rows).
Benchmark source commit: `{manifest.get('benchmark_git_commit')}`.
Training: three epochs, 660 optimizer steps, eight generations per prompt,
per-device batch eight, gradient accumulation two, 4-bit QLoRA, 8192 maximum
sequence length, 4096 maximum completion length, frozen vision tower.
Gemma's MoE expert LoRA requires dropout 0 instead of the original Qwen 0.1.
The training prompt has no VQA system instruction. Evaluation retains the
benchmark VQA system instruction. See the run manifest for all parameters,
trainable modules, environment, and command.
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--check_auth", action="store_true",
                        help="Read-only preflight for target namespace before long training")
    args = parser.parse_args()
    if not args.check_auth and not args.variant:
        parser.error("--variant is required for publication")
    # A separate token avoids using an unrelated cached account. Never record it.
    hub_token = os.environ.get("GEMMA_HF_TOKEN") or os.environ.get("HF_TOKEN")
    if not hub_token:
        raise RuntimeError("GEMMA_HF_TOKEN or HF_TOKEN must be set in the process environment")
    api = HfApi(token=hub_token)
    identity = api.whoami()
    namespace = hub_repo_id("base").split("/")[0]
    organizations = {org.get("name") for org in identity.get("orgs", [])}
    if identity.get("name") != namespace and namespace not in organizations:
        raise RuntimeError(f"Authenticated Hub user is not the target namespace: {identity.get('name')}")
    access = identity.get("auth", {}).get("accessToken", {})
    role = access.get("role")
    if role == "fineGrained":
        scopes = access.get("fineGrained", {}).get("scoped", [])
        writable = any(
            scope.get("entity", {}).get("type") in ("user", "organization")
            and scope.get("entity", {}).get("name") == namespace
            and "repo.write" in scope.get("permissions", [])
            for scope in scopes
        )
        if not writable:
            raise RuntimeError(f"Fine-grained Hub token lacks repo.write for {namespace}")
    elif role != "write":
        raise RuntimeError(f"Hub token has no verified write permission: role={role!r}")
    if args.check_auth:
        for variant in ([args.variant] if args.variant else VARIANTS):
            repo = hub_repo_id(variant)
            if api.repo_exists(repo, repo_type="model"):
                raise RuntimeError(f"Target Hub repository already exists: {repo}")
        targets = args.variant or "all four conditions"
        print(f"Hub namespace {namespace} is authenticated; target repositories available: {targets}")
        return
    adapter, train_manifest = validate_finished_run(args.variant)
    record_path = adapter.parent / "hub_publication.json"
    if record_path.exists():
        raise RuntimeError(f"Refusing to overwrite publication record: {record_path}")
    repo_id = hub_repo_id(args.variant)
    if api.repo_exists(repo_id, repo_type="model"):
        raise RuntimeError(f"Refusing to overwrite existing Hub repository: {repo_id}")
    reload_record = adapter.parent / "adapter_reload.json"
    subprocess.run([sys.executable, str(ROOT / "verify_final_adapter.py"),
                    "--adapter", str(adapter), "--output", str(reload_record)], check=True)
    reload_info = json.loads(reload_record.read_text())
    if reload_info.get("status") != "completed":
        raise RuntimeError("Final adapter reload did not complete")
    card = adapter / "README.md"
    if card.exists() and "# Model Card for Model ID" not in card.read_text(encoding="utf-8"):
        raise RuntimeError(f"Refusing to overwrite a non-template model card: {card}")
    card.write_text(model_card(args.variant, train_manifest), encoding="utf-8")
    record = provenance(sys.argv, TRAIN_DATASET)
    record.update({"status": "starting", "repo_id": repo_id,
                   "adapter_path": str(adapter.resolve()),
                   "training_manifest_sha256": hashlib.sha256(
                       (adapter.parent / "manifest.json").read_bytes()).hexdigest(),
                   "started_at_epoch_seconds": time.time()})
    save_json(record_path, record)
    try:
        api.create_repo(repo_id, repo_type="model", private=False, exist_ok=False)
        commit = api.upload_folder(repo_id=repo_id, repo_type="model",
                                   folder_path=str(adapter),
                                   commit_message=f"Publish final {args.variant} GRPO adapter")
        revision = commit.oid
        if not isinstance(revision, str) or len(revision) != 40:
            raise RuntimeError(f"Hub did not return an immutable commit: {revision!r}")
        remote_config = json.loads(Path(hf_hub_download(repo_id, "adapter_config.json",
                                                       revision=revision, token=hub_token)).read_text())
        if remote_config.get("base_model_name_or_path") != MODEL_ID:
            raise RuntimeError("Published adapter configuration failed remote verification")
        record.update({"status": "completed", "hub_commit": revision,
                       "hub_url": f"https://huggingface.co/{repo_id}/tree/{revision}"})
    except Exception as error:
        record.update({"status": "failed", "error": f"{type(error).__name__}: {error}"})
        raise
    finally:
        record["completed_at_epoch_seconds"] = time.time()
        save_json(record_path, record)


if __name__ == "__main__":
    main()
