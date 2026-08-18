"""GRPO (+ GSPO) training for Qwen3.5-4B on the 4 variants of
``yobro4619/final_common_train``. One script, CLI-selectable variant.

Usage:
    python grpo_train.py --variant base
    python grpo_train.py --variant direct --push_to_hub
"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass

from datasets import load_dataset
from unsloth import FastVisionModel  # must be imported before trl/transformers
from trl import GRPOConfig, GRPOTrainer

from rewards import correctness_reward, format_reward


def _patch_qwen3_5_for_missing_mm_token_type_ids() -> None:
    """Auto-derive `mm_token_type_ids` from `input_ids` when the trainer drops it.

    TRL/Unsloth's GRPOTrainer doesn't propagate `mm_token_type_ids` from the
    processor output through to the training-time forward pass, but Qwen3.5's
    `compute_3d_position_ids` requires it whenever `image_grid_thw` is present
    (M-RoPE). Patching it inside `grpo_train.py` (instead of in
    `unsloth_compiled_cache/`) is necessary because Unsloth regenerates the
    compiled cache on every run, wiping any direct edits.

    `mm_token_type_ids` semantics: 0 = text, 1 = image, 2 = video. We rebuild
    it from the known image/video token IDs in `model.config`.
    """
    import torch
    from transformers.models.qwen3_5 import modeling_qwen3_5

    Q = modeling_qwen3_5.Qwen3_5Model
    if getattr(Q, "_mm_token_type_ids_autofill_patched", False):
        return

    orig_fn = Q.compute_3d_position_ids

    def patched(
        self,
        input_ids,
        inputs_embeds,
        image_grid_thw=None,
        video_grid_thw=None,
        attention_mask=None,
        past_key_values=None,
        mm_token_type_ids=None,
    ):
        if (
            mm_token_type_ids is None
            and input_ids is not None
            and (image_grid_thw is not None or video_grid_thw is not None)
        ):
            cfg = self.config
            image_id = getattr(cfg, "image_token_id", None)
            video_id = getattr(cfg, "video_token_id", None)
            mtt = torch.zeros_like(input_ids, dtype=torch.long)
            if image_id is not None:
                mtt[input_ids == image_id] = 1
            if video_id is not None:
                mtt[input_ids == video_id] = 2
            mm_token_type_ids = mtt
        return orig_fn(
            self,
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            mm_token_type_ids=mm_token_type_ids,
        )

    Q.compute_3d_position_ids = patched
    Q._mm_token_type_ids_autofill_patched = True


_patch_qwen3_5_for_missing_mm_token_type_ids()

SRC_REPO = "yobro4619/final_common_train"
MODEL_ID = "Qwen/Qwen3.5-4B"
MAX_SEQ_LENGTH = 8192  # must accommodate max_prompt (4096) + max_completion (4096)
IMAGE_SIZE = (512, 512)


@dataclass(frozen=True)
class VariantCfg:
    question_col: str
    answer_col: str


VARIANTS: dict[str, VariantCfg] = {
    "base": VariantCfg("final_question_base", "ground_truth_base"),
    "subques": VariantCfg("final_question_subques", "ground_truth_subques"),
    "chat": VariantCfg("final_question_chat", "ground_truth_chat"),
    "direct": VariantCfg("final_question_direct", "ground_truth_direct"),
}


def resize_rgb(example):
    img = example["image"]
    if img.mode != "RGB":
        img = img.convert("RGB")
    example["image"] = img.resize(IMAGE_SIZE)
    return example


def build_prompt(example, cfg: VariantCfg):
    # Qwen3.5's chat template auto-prepends '<think>\n' to the assistant turn,
    # so we pass the question verbatim and let the native <think>...</think>
    # format drive the reasoning. No custom reasoning/answer tags.
    question = example[cfg.question_col]
    return {
        "prompt": [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": str(question)},
                ],
            }
        ],
        "answer": str(example[cfg.answer_col]),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True, choices=list(VARIANTS))
    p.add_argument("--output_dir", default=None)
    p.add_argument("--max_steps", type=int, default=None)
    p.add_argument("--num_train_epochs", type=float, default=3.0)
    p.add_argument("--num_generations", type=int, default=8)
    p.add_argument("--max_prompt_length", type=int, default=4096)
    p.add_argument("--max_completion_length", type=int, default=4096)
    p.add_argument("--vllm_gpu_memory_utilization", type=float, default=0.30)
    p.add_argument("--push_to_hub", action="store_true")
    p.add_argument("--hub_model_id", default=None)
    p.add_argument("--hf_token", default=os.environ.get("HF_TOKEN"))
    p.add_argument(
        "--report_to",
        default="wandb",
        choices=["wandb", "none"],
        help="Monitoring backend. Requires `wandb login` once on first use.",
    )
    p.add_argument("--run_name", default=None)
    p.add_argument("--wandb_project", default="vlm-rl-grpo")
    p.add_argument(
        "--resume_from_checkpoint",
        nargs="?",
        const="auto",
        default=None,
        help=(
            "Resume training from a checkpoint. Pass --resume_from_checkpoint with no "
            "value (or 'auto') to auto-detect the latest checkpoint-* in output_dir; "
            "pass a path to resume from a specific checkpoint."
        ),
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = VARIANTS[args.variant]
    output_dir = (
        args.output_dir
        or f"outputs/qwen3_5_4b_grpo_{args.variant}"
    )
    os.makedirs(output_dir, exist_ok=True)

    if args.report_to == "wandb":
        os.environ.setdefault("WANDB_PROJECT", args.wandb_project)
    run_name = args.run_name or f"qwen3_5_4b_grpo_{args.variant}"

    # 1) Dataset — load, resize, reshape into {prompt, image, answer}.
    # No row filtering: all 440 samples are kept for every variant. Rows with
    # missing/junk answers get a 0 reward from correctness_reward but won't
    # crash anything.
    ds = load_dataset(SRC_REPO, split="train", token=args.hf_token)
    ds = ds.map(resize_rgb)
    keep_cols = {"image"}
    ds = ds.map(
        lambda ex: build_prompt(ex, cfg),
        remove_columns=[c for c in ds.column_names if c not in keep_cols],
    )
    print(
        f"[{args.variant}] dataset: {len(ds)} rows "
        f"(question={cfg.question_col}, answer={cfg.answer_col})"
    )

    # 2) Model + LoRA — 4-bit base (QLoRA), language layers only
    model, tokenizer = FastVisionModel.from_pretrained(
        model_name=MODEL_ID,
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=True,
        fast_inference=False,
    )
    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=16,
        lora_alpha=16,
        lora_dropout=0.1,
        bias="none",
        random_state=3407,
        use_gradient_checkpointing="unsloth",
    )

    # 3) GRPO + GSPO config
    training_args = GRPOConfig(
        output_dir=output_dir,
        learning_rate=5e-6,
        adam_beta1=0.9,
        adam_beta2=0.99,
        weight_decay=0.1,
        warmup_ratio=0.05,
        lr_scheduler_type="cosine",
        optim="adamw_8bit",
        bf16=True,
        logging_steps=1,
        log_completions=False,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=2,
        num_generations=args.num_generations,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
        num_train_epochs=args.num_train_epochs,
        max_steps=args.max_steps if args.max_steps is not None else -1,
        save_steps=220,
        max_grad_norm=0.1,
        report_to=args.report_to,
        run_name=run_name,
        # GSPO enablement:
        importance_sampling_level="sequence",
        mask_truncated_completions=False,
        loss_type="dr_grpo",
        beta=0.0,
        temperature=1.0,
    )

    trainer = GRPOTrainer(
        model=model,
        args=training_args,
        processing_class=tokenizer,
        reward_funcs=[format_reward, correctness_reward],
        train_dataset=ds,
    )
    # resume_from_checkpoint:
    #   None      -> start fresh
    #   "auto"    -> Trainer auto-detects latest checkpoint-* in output_dir
    #   "<path>"  -> resume from that exact checkpoint dir
    resume = args.resume_from_checkpoint
    if resume == "auto":
        resume = True  # HF Trainer's sentinel for "find latest"
    if resume:
        print(f"[{args.variant}] resuming from checkpoint: {resume!r}")
    trainer.train(resume_from_checkpoint=resume)

    # 4) Save LoRA adapters
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"[{args.variant}] LoRA saved to {output_dir}")

    if args.push_to_hub:
        repo = args.hub_model_id or f"yobro4619/qwen3_5_4b_grpo_{args.variant}"
        model.push_to_hub(repo, token=args.hf_token)
        tokenizer.push_to_hub(repo, token=args.hf_token)
        print(f"[{args.variant}] pushed to https://huggingface.co/{repo}")


if __name__ == "__main__":
    main()
