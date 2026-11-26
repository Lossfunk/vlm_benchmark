#!/usr/bin/env python
"""Four independent Gemma 4 QLoRA GRPO runs; --smoke checks full-size steps."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
from unsloth import FastVisionModel  # must precede TRL and Transformers
import bitsandbytes as bnb
import torch
from datasets import load_dataset
from trl import GRPOConfig, GRPOTrainer
from transformers import TrainerCallback

from protocol import (
    OUTPUTS, MODEL_ID, MODEL_REVISION, TRAIN_DATASET, TRAIN_REVISION, VARIANTS,
    MAX_SEQ_LENGTH, CHECKPOINT_INTERVAL, REQUIRED_CHECKPOINT_STEPS,
    audit_trainable, correctness_reward, format_reward,
    image_rgb_512, model_and_processor, parameter_storage_audit,
    patch_gemma4_training_multimodal_inputs,
    provenance, save_json, smoke_validation_dir, train_prompt,
)


def args_parse():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True, choices=VARIANTS)
    p.add_argument("--output_dir", type=Path)
    p.add_argument("--smoke", action="store_true", help="Short GRPO run in a separate directory")
    p.add_argument("--smoke_steps", type=int, default=2,
                   help="Optimizer steps in smoke mode; default covers Qwen's first rewarding step")
    p.add_argument("--resume_from_checkpoint", type=Path, help="Explicit compatible checkpoint only")
    p.add_argument("--vllm_server", action="store_true",
                   help="Generate with the separately validated local vLLM server")
    return p.parse_args()


def load_training_data(variant: str):
    qcol, acol = VARIANTS[variant]
    ds = load_dataset(TRAIN_DATASET, revision=TRAIN_REVISION, split="train")
    if len(ds) != 440:
        raise RuntimeError(f"Expected 440 train rows, found {len(ds)}")
    for col in ("image", qcol, acol):
        if col not in ds.column_names:
            raise RuntimeError(f"Missing training column {col}")
    ds = ds.map(lambda row: {"image": image_rgb_512(row["image"])})
    ds = ds.map(
        lambda row: {"prompt": train_prompt(row[qcol]), "answer": str(row[acol])},
        remove_columns=[c for c in ds.column_names if c != "image"],
    )
    return ds


def validate_resume(checkpoint: Path, output: Path, manifest: dict, variant: str):
    checkpoint = checkpoint.resolve()
    if not checkpoint.is_dir() or checkpoint.parent != (output / "checkpoints").resolve():
        raise RuntimeError("Resume checkpoint must be an existing child of this run's checkpoints directory")
    if not checkpoint.name.startswith("checkpoint-") or not (checkpoint / "trainer_state.json").is_file():
        raise RuntimeError("Resume path is not a complete Trainer checkpoint")
    old = json.loads((output / "manifest.json").read_text())
    for key, value in (("variant", variant), ("model_id", MODEL_ID), ("model_revision", MODEL_REVISION),
                       ("dataset_id", TRAIN_DATASET), ("dataset_revision", TRAIN_REVISION)):
        if old.get(key) != value:
            raise RuntimeError(f"Resume manifest mismatch: {key}")
    if old.get("training_config") != manifest["training_config"]:
        raise RuntimeError("Resume training configuration differs")
    if old.get("code_sha256") != manifest["code_sha256"]:
        raise RuntimeError("Resume code hashes differ")
    return checkpoint


class StopAfterOptimizerSteps(TrainerCallback):
    """Keep the full three-epoch LR schedule while measuring a few real steps."""

    def __init__(self, steps: int):
        self.steps = steps

    def on_step_end(self, args, state, control, **kwargs):
        if state.global_step >= self.steps:
            control.should_training_stop = True
        return control


class RecordOptimizerStepResources(TrainerCallback):
    """Record elapsed time and CUDA peaks for every optimizer step."""

    def __init__(self, path: Path, save_final_checkpoint: bool = False):
        self.path = path
        self.save_final_checkpoint = save_final_checkpoint
        self.started_at = None

    def on_step_begin(self, args, state, control, **kwargs):
        torch.cuda.reset_peak_memory_stats()
        self.started_at = time.perf_counter()
        return control

    def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
        invalid = [name for name, param in model.named_parameters()
                   if param.grad is not None and not torch.isfinite(param.grad).all().item()]
        if invalid:
            raise RuntimeError(f"Non-finite gradients before optimizer step {state.global_step + 1}: {invalid[:8]}")
        return control

    def on_step_end(self, args, state, control, **kwargs):
        if self.started_at is None:
            raise RuntimeError("Optimizer step ended without a start timestamp")
        record = {
            "global_step": state.global_step,
            "epoch": state.epoch,
            "wall_seconds": time.perf_counter() - self.started_at,
            "cuda_peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
            "cuda_peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 2**20, 1),
        }
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        self.started_at = None
        if self.save_final_checkpoint and state.global_step == state.max_steps:
            control.should_save = True
        return control


def main():
    args = args_parse()
    if args.vllm_server:
        import importlib.metadata as metadata
        if metadata.version("trl") != "0.22.2" or metadata.version("transformers") != "5.5.0":
            raise RuntimeError("Use the versions in requirements-trainer.txt")
    variant = args.variant
    suffix = f"smoke_{variant}_{int(time.time())}" if args.smoke else variant
    output = (args.output_dir or OUTPUTS / "runs" / suffix).resolve()
    checkpoint_dir = output / "checkpoints"
    if args.smoke and args.resume_from_checkpoint:
        raise RuntimeError("Smoke runs must start fresh")
    if args.smoke_steps < 1:
        raise RuntimeError("--smoke_steps must be positive")
    if not args.smoke and args.smoke_steps != 2:
        raise RuntimeError("--smoke_steps is only meaningful with --smoke")

    training_config = {
        "load_in_4bit": True, "max_seq_length": MAX_SEQ_LENGTH,
        "device_map": "auto",
        "image_size": [512, 512], "finetune_vision_layers": False,
        "finetune_language_layers": True, "finetune_attention_modules": True,
        "finetune_mlp_modules": True, "lora_rank": 16, "lora_alpha": 16,
        "lora_dropout": 0.0, "lora_bias": "none", "seed": 3407,
        "gradient_checkpointing": "unsloth", "learning_rate": 5e-6,
        "adam_beta1": 0.9, "adam_beta2": 0.99, "weight_decay": 0.1,
        "warmup_ratio": 0.05, "scheduler": "cosine", "optimizer": "adamw_8bit",
        "bf16": True, "per_device_train_batch_size": 8,
        "gradient_accumulation_steps": 2, "num_generations": 8,
        "generation_batch_size": 16,
        "generation_backend": "vllm_server" if args.vllm_server else "transformers",
        "vllm_importance_sampling_correction": False if args.vllm_server else None,
        "max_prompt_length": 4096, "max_completion_length": 4096,
        "num_train_epochs": 3, "max_steps": -1,
        "smoke_stop_after_optimizer_steps": args.smoke_steps if args.smoke else None,
        "save_steps": CHECKPOINT_INTERVAL, "save_total_limit": None,
        "max_grad_norm": 0.1,
        "importance_sampling_level": "sequence",
        "mask_truncated_completions": False, "loss_type": "dr_grpo",
        "beta": 0.0, "temperature": 1.0,
        "reward_weights": {"format": 0.3, "correctness": 0.7},
        "enable_thinking": True, "training_system_instruction": None,
    }
    manifest = provenance(sys.argv, TRAIN_DATASET)
    manifest.update({"variant": variant, "mode": "smoke" if args.smoke else "full", "status": "starting",
                     "training_config": training_config, "adapter_path": str(output / "final_adapter")})
    if not args.smoke:
        gate_file = smoke_validation_dir(
            args.vllm_server, os.environ.get("GEMMA_VLLM_REMOTE") == "1"
        ) / "manifest.json"
        if not gate_file.is_file():
            raise RuntimeError(f"Full training requires completed smoke validation: {gate_file}")
        gate = json.loads(gate_file.read_text())
        if gate.get("status") != "completed" or gate.get("model_id") != MODEL_ID or gate.get("model_revision") != MODEL_REVISION:
            raise RuntimeError("Gemma compatibility smoke gate is incomplete or uses another model")
        gate_scripts = ["protocol.py", "train.py", "smoke_validate.py", "../rewards.py"]
        if args.vllm_server:
            gate_scripts += ["gemma_vllm_backend.py", "gemma_vllm_server.py", "gemma_vllm_worker.py", "vllm_weights.py", "remote_sync.py"]
        for script in gate_scripts:
            if gate.get("code_sha256", {}).get(script) != manifest["code_sha256"].get(script):
                raise RuntimeError(f"Smoke gate code changed: {script}; rerun smoke validation")
    if args.resume_from_checkpoint:
        resume = validate_resume(args.resume_from_checkpoint, output, manifest, variant)
        manifest["resumed_from_checkpoint"] = str(resume)
    else:
        resume = None
        if output.exists() and any(output.iterdir()):
            raise RuntimeError(f"Refusing to overwrite nonempty run directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / "manifest.json", manifest)

    backend = None
    try:
        ds = load_training_data(variant)
        manifest["train_rows"] = len(ds)
        model, processor = model_and_processor()
        manifest["base_parameter_storage"] = parameter_storage_audit(model)
        storage = manifest["base_parameter_storage"]
        if not storage["expert_4bit_tensor_names"] or storage["expert_unquantized_tensor_names"]:
            raise RuntimeError(
                "Gemma MoE expert weights are not all bitsandbytes 4-bit parameters: "
                f"{storage['expert_unquantized_tensor_names'][:8]}"
            )
        # Keep the original TRL prompt/reward/loss path for both backends.
        ds = ds.map(lambda row: {"prompt": processor.apply_chat_template(
            row["prompt"], tokenize=False, add_generation_prompt=True,
            enable_thinking=True,
        )})
        first_prompt = ds[0]["prompt"]
        if "<|think|>" not in first_prompt or "<|image|>" not in first_prompt or "</think>" in first_prompt:
            raise RuntimeError("Gemma thinking/image prompt did not render as expected")
        # TRL 0.22.2 decodes generated completions with
        # skip_special_tokens=True. For Gemma this removes <channel|>, making
        # both rewards zero. Only the completion decode calls this with True;
        # force False so the native boundary reaches the reward functions.
        original_batch_decode = processor.batch_decode
        capture = {"enabled": False, "calls": 0}
        def batch_decode_with_gemma_boundaries(*decode_args, **decode_kwargs):
            if decode_kwargs.get("skip_special_tokens") is True:
                decode_kwargs["skip_special_tokens"] = False
                completion_decode = True
            else:
                completion_decode = False
            decoded = original_batch_decode(*decode_args, **decode_kwargs)
            if args.smoke and capture["enabled"] and completion_decode and capture["calls"] < 4:
                capture["calls"] += 1
                with (output / "smoke_completions.jsonl").open("a", encoding="utf-8") as log:
                    log.write(json.dumps({"batch_decode_call": capture["calls"],
                                          "raw_texts": decoded}, ensure_ascii=False) + "\n")
            return decoded
        processor.batch_decode = batch_decode_with_gemma_boundaries
        test_ids = processor.tokenizer("<|channel>thought\nreason<channel|>3<turn|>",
                                       add_special_tokens=False)["input_ids"]
        if "<channel|>" not in processor.batch_decode([test_ids], skip_special_tokens=True)[0]:
            raise RuntimeError("Gemma thought boundary was stripped before reward scoring")
        capture["enabled"] = True
        manifest["gemma_completion_decode_preserves_special_tokens"] = True
        manifest["rendered_train_prompt_prefix"] = first_prompt[:200]
        quantized = sum(isinstance(m, bnb.nn.Linear4bit) for m in model.modules())
        if quantized == 0:
            raise RuntimeError("Model has no bitsandbytes Linear4bit layers")
        manifest["quantized_linear4bit_modules"] = quantized
        model = FastVisionModel.get_peft_model(
            model,
            finetune_vision_layers=False,
            finetune_language_layers=True,
            finetune_attention_modules=True,
            finetune_mlp_modules=True,
            r=16, lora_alpha=16, lora_dropout=0.0, bias="none",
            random_state=3407, use_gradient_checkpointing="unsloth",
        )
        manifest["gemma_multimodal_forward_patch"] = patch_gemma4_training_multimodal_inputs(
            processor, first_prompt, ds[0]["image"]
        )
        manifest["lora_audit"] = audit_trainable(model)
        manifest["status"] = "training"
        save_json(output / "manifest.json", manifest)

        config = GRPOConfig(
            output_dir=str(checkpoint_dir),
            learning_rate=5e-6, adam_beta1=0.9, adam_beta2=0.99,
            weight_decay=0.1, warmup_ratio=0.05, lr_scheduler_type="cosine",
            optim="adamw_8bit", bf16=True, logging_steps=1,
            log_completions=False, per_device_train_batch_size=8,
            gradient_accumulation_steps=2, num_generations=8,
            generation_batch_size=16,
            max_prompt_length=4096, max_completion_length=4096,
            num_train_epochs=3, max_steps=-1,
            save_steps=CHECKPOINT_INTERVAL, save_total_limit=None,
            max_grad_norm=0.1, report_to="none",
            importance_sampling_level="sequence", mask_truncated_completions=False,
            loss_type="dr_grpo", beta=0.0, temperature=1.0, seed=3407,
        )
        resolved_batch = {
            "per_device_train_batch_size": config.per_device_train_batch_size,
            "gradient_accumulation_steps": config.gradient_accumulation_steps,
            "num_generations": config.num_generations,
            "generation_batch_size": config.generation_batch_size,
            "steps_per_generation": config.steps_per_generation,
        }
        manifest["resolved_grpo_batch_config"] = resolved_batch
        if resolved_batch != {
            "per_device_train_batch_size": 8,
            "gradient_accumulation_steps": 2,
            "num_generations": 8,
            "generation_batch_size": 16,
            "steps_per_generation": 2,
        }:
            raise RuntimeError(f"GRPO trainer changed a locked batch setting: {resolved_batch}")
        save_json(output / "manifest.json", manifest)
        trainer = GRPOTrainer(
            model=model, args=config, processing_class=processor,
            reward_funcs=[format_reward, correctness_reward], train_dataset=ds,
            callbacks=([RecordOptimizerStepResources(output / "optimizer_steps.jsonl"),
                        StopAfterOptimizerSteps(args.smoke_steps)] if args.smoke else
                       [RecordOptimizerStepResources(output / "optimizer_steps.jsonl",
                                                     save_final_checkpoint=True)]),
        )
        if args.vllm_server:
            from gemma_vllm_backend import GemmaVLLMBackend
            backend = GemmaVLLMBackend(trainer, model, processor, output)
            manifest["vllm_server_environment"] = backend.server_info
            manifest["vllm_backend"] = "remote_model_generate_original_trl"
            manifest["vllm_sampling_seed"] = "3407 + global_step"
        before = ({n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}
                  if args.smoke else None)
        result = trainer.train(resume_from_checkpoint=str(resume) if resume else None)
        manifest["train_metrics"] = result.metrics
        manifest["global_step"] = trainer.state.global_step
        manifest["completed_epochs"] = trainer.state.epoch
        if args.smoke and trainer.state.global_step != args.smoke_steps:
            raise RuntimeError(f"Smoke stopped at step {trainer.state.global_step}, expected {args.smoke_steps}")
        if not args.smoke and (trainer.state.epoch is None or trainer.state.epoch < 2.999):
            raise RuntimeError(f"Full run ended before three epochs: {trainer.state.epoch}")
        if not args.smoke:
            if trainer.state.global_step != 660:
                raise RuntimeError(f"Full run ended at step {trainer.state.global_step}, expected 660")
            checkpoints = [checkpoint_dir / f"checkpoint-{step}" for step in REQUIRED_CHECKPOINT_STEPS]
            if any(not (path / "trainer_state.json").is_file() for path in checkpoints):
                raise RuntimeError(
                    f"Full run is missing a required checkpoint from {REQUIRED_CHECKPOINT_STEPS}"
                )
            manifest["checkpoint_paths"] = [str(path) for path in checkpoints]
        if args.smoke:
            changed = [n for n, p in model.named_parameters()
                       if p.requires_grad and not torch.equal(p.detach().cpu(), before[n])]
            manifest["changed_lora_tensors_after_step"] = changed
            if args.vllm_server:
                # The second step is the first nonzero learning-rate update.
                # Verify the server also accepts the newly trained adapter.
                backend.sync_weights()
                manifest["post_training_vllm_probe"] = backend.probe_updated_model()
                manifest["post_training_vllm_sync_completed"] = True
            if not changed:
                raise RuntimeError("Smoke GRPO did not update any LoRA tensor; inspect rewards and learning rate")
        if any(not torch.isfinite(p).all().item() for p in model.parameters() if p.requires_grad):
            raise RuntimeError("Trained LoRA contains non-finite weights")
        manifest["final_lora_weights_finite"] = True
        manifest["final_lora_audit"] = audit_trainable(model)
        manifest["final_parameter_storage"] = parameter_storage_audit(model)
        if manifest["final_parameter_storage"]["expert_unquantized_tensor_names"]:
            raise RuntimeError("MoE experts lost their 4-bit storage")
        final_adapter = output / "final_adapter"
        model.save_pretrained(str(final_adapter))
        processor.save_pretrained(str(final_adapter))
        if not (final_adapter / "adapter_config.json").is_file():
            raise RuntimeError("Adapter save is incomplete")
        manifest["status"] = "completed"
    except Exception as error:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(error).__name__}: {error}"
        manifest["traceback"] = traceback.format_exc()
        raise
    finally:
        if backend is not None:
            backend.close()
        manifest["completed_at_epoch_seconds"] = time.time()
        save_json(output / "manifest.json", manifest)


if __name__ == "__main__":
    main()
