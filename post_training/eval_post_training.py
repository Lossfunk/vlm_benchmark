"""Evaluate post-trained Qwen3.5-4B GRPO LoRA adapters (and the untrained
base model) on the 100-sample TEST split of ``yobro4619/final_common_train``.

One script, parametrized by ``--variant`` and ``--mode``. Produces a single
JSON per (model, variant) with **generic** field names (``final_question`` /
``ground_truth`` / ``model_answer``) — the variant is captured in its own
``variant`` field, so a dedicated judge for this eval reads the generic keys
(no ``_direct`` suffix; this eval does NOT target the parent
``llm_judge_direct.py`` Format B).

Eval matrix (driven by run_all_evals.sh):
  - base Qwen3.5-4B (no adapter)  on each of base/subques/chat/direct  (4 files)
  - grpo_<V>                      on its own variant V                 (4 files)

Usage:
    python eval_post_training.py --mode grpo       --variant base
    python eval_post_training.py --mode base_model --variant direct --limit 3
"""

from __future__ import annotations

import os

# Blackwell (sm_120) lands at torch index 0 under the default FASTEST_FIRST
# ordering; pin to PCI order so CUDA_VISIBLE_DEVICES means what the launcher
# intends (matches the training-side gotcha documented in CLAUDE.md).
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

import argparse
import json
import sys

# rewards.py lives next to this script; make the import cwd-independent.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from unsloth import FastVisionModel  # noqa: E402  must precede transformers/peft

import torch  # noqa: E402
from datasets import load_dataset  # noqa: E402
from peft import PeftModel  # noqa: E402
from tqdm import tqdm  # noqa: E402

from rewards import _extract_final_answer  # noqa: E402  same logic as training


def _patch_qwen3_5_for_missing_mm_token_type_ids() -> None:
    """Defensive M-RoPE fix — identical to the patch in ``grpo_train.py``
    (that file is the source of truth). Qwen3.5's ``compute_3d_position_ids``
    requires ``mm_token_type_ids`` whenever ``image_grid_thw`` is present; if
    any processor/path drops it we re-derive it from ``input_ids``
    (text=0, image=1, video=2). Class-level and idempotent.
    """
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

MODEL_ID = "Qwen/Qwen3.5-4B"
SRC_REPO = "yobro4619/final_common_train"
TEST_SPLIT = "test"
MAX_SEQ_LENGTH = 8192
IMAGE_SIZE = (512, 512)  # same preprocessing as grpo_train.py:resize_rgb

# Verbatim VQA system-prompt instruction block from
# model_running/model_files/llava_next_modified.py (lines 33-40). The
# reference's trailing "Question: {q}\n\nOutput:" completion scaffold is
# dropped: this is a chat VLM, so the question goes in the user turn and
# Qwen3.5's native <think>...</think> replaces the "Output:" cue.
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

# variant -> (question column, ground-truth column) in the test split
VARIANTS: dict[str, tuple[str, str]] = {
    "base": ("final_question_base", "ground_truth_base"),
    "subques": ("final_question_subques", "ground_truth_subques"),
    "chat": ("final_question_chat", "ground_truth_chat"),
    "direct": ("final_question_direct", "ground_truth_direct"),
}

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def resolve_adapter(variant: str, hf_token: str | None, override: str | None) -> str:
    """Resolve the LoRA adapter reference for ``grpo`` mode.

    Order: explicit --adapter override -> HF repo
    ``yobro4619/qwen3_5_4b_grpo_<variant>`` -> local final adapter dir ->
    local latest ``checkpoint-N`` with an adapter -> hard error. This lets the
    script be staged *before* chat/direct training finishes: it simply errors
    that variant loudly until its HF repo (or local adapter) exists.
    """
    if override:
        print(f"[{variant}] adapter (override): {override}")
        return override

    hf_id = f"yobro4619/qwen3_5_4b_grpo_{variant}"
    try:
        from huggingface_hub import HfApi

        HfApi().model_info(hf_id, token=hf_token)
        print(f"[{variant}] adapter (HF): {hf_id}")
        return hf_id
    except Exception as e:  # 404 / auth / offline -> fall back to local
        print(f"[{variant}] HF repo {hf_id} unavailable ({type(e).__name__}); "
              f"trying local outputs")

    local_dir = os.path.join(
        _SCRIPT_DIR, "post_training", "outputs", f"qwen3_5_4b_grpo_{variant}"
    )
    if os.path.isfile(os.path.join(local_dir, "adapter_config.json")):
        print(f"[{variant}] adapter (local final): {local_dir}")
        return local_dir

    if os.path.isdir(local_dir):
        ckpts = sorted(
            (d for d in os.listdir(local_dir) if d.startswith("checkpoint-")),
            key=lambda d: int(d.split("-")[1]),
        )
        for ck in reversed(ckpts):
            cdir = os.path.join(local_dir, ck)
            if os.path.isfile(os.path.join(cdir, "adapter_config.json")):
                print(f"[{variant}] adapter (local {ck}): {cdir}")
                return cdir

    raise SystemExit(
        f"[{variant}] no adapter available yet — neither HF repo {hf_id} nor a "
        f"local adapter under {local_dir} exists. chat/direct training may "
        f"still be running; re-run this variant once its HF repo appears."
    )


def build_messages(question: str) -> list[dict]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": [
                {"type": "image"},
                {"type": "text", "text": str(question)},
            ],
        },
    ]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True, choices=list(VARIANTS))
    p.add_argument("--mode", required=True, choices=["base_model", "grpo"])
    p.add_argument(
        "--adapter",
        default=None,
        help="grpo mode only: explicit adapter path or HF id (overrides "
        "auto-resolution).",
    )
    p.add_argument("--max_new_tokens", type=int, default=2048)
    p.add_argument("--limit", type=int, default=None, help="smoke test: first N rows")
    p.add_argument("--output_dir", default=os.path.join(_SCRIPT_DIR, "eval_results"))
    p.add_argument("--hf_token", default=os.environ.get("HF_TOKEN"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    qcol, acol = VARIANTS[args.variant]

    if args.mode == "base_model":
        model_name = "qwen3_5_4b_base"
        out_name = f"qwen3_5_4b_base_{args.variant}.json"
    else:
        model_name = f"qwen3_5_4b_grpo_{args.variant}"
        out_name = f"qwen3_5_4b_grpo_{args.variant}.json"

    os.makedirs(args.output_dir, exist_ok=True)
    out_file = os.path.join(args.output_dir, out_name)

    # Resolve the adapter BEFORE the (slow) model load so a missing chat/direct
    # adapter fails fast.
    adapter_ref = None
    if args.mode == "grpo":
        adapter_ref = resolve_adapter(args.variant, args.hf_token, args.adapter)

    # ---- dataset (test split) -------------------------------------------
    ds = load_dataset(SRC_REPO, split=TEST_SPLIT, token=args.hf_token)
    if args.limit is not None:
        ds = ds.select(range(min(args.limit, len(ds))))
    print(
        f"[{model_name}/{args.variant}] test rows: {len(ds)} "
        f"(question={qcol}, gt={acol}) -> {out_file}"
    )

    # ---- resume support --------------------------------------------------
    results: list[dict] = []
    done_ids: set[str] = set()
    if os.path.isfile(out_file):
        try:
            with open(out_file) as f:
                results = json.load(f)
            done_ids = {str(r.get("id")) for r in results}
            print(f"[{model_name}/{args.variant}] resuming: "
                  f"{len(done_ids)} already done")
        except Exception:
            results, done_ids = [], set()

    # ---- model ----------------------------------------------------------
    model, tokenizer = FastVisionModel.from_pretrained(
        model_name=MODEL_ID,
        max_seq_length=MAX_SEQ_LENGTH,
        load_in_4bit=True,
        fast_inference=False,
    )
    if adapter_ref is not None:
        model = PeftModel.from_pretrained(model, adapter_ref, token=args.hf_token)
    FastVisionModel.for_inference(model)

    tok = getattr(tokenizer, "tokenizer", tokenizer)
    pad_id = getattr(tok, "eos_token_id", None)
    gen_kwargs = dict(
        max_new_tokens=args.max_new_tokens,
        do_sample=False,  # deterministic, matches the llava reference
        use_cache=True,
    )
    if pad_id is not None:
        gen_kwargs["pad_token_id"] = pad_id

    # ---- inference loop -------------------------------------------------
    n_new = 0
    for row in tqdm(ds, total=len(ds), desc=f"{model_name}/{args.variant}"):
        sid = str(row.get("id"))
        if sid in done_ids:
            continue
        try:
            img = row["image"]
            if img.mode != "RGB":
                img = img.convert("RGB")
            img = img.resize(IMAGE_SIZE)

            question = row[qcol]
            gt = row[acol]

            input_text = tokenizer.apply_chat_template(
                build_messages(question), add_generation_prompt=True
            )
            inputs = tokenizer(
                img, input_text, add_special_tokens=False, return_tensors="pt"
            ).to(model.device)

            with torch.inference_mode():
                out = model.generate(**inputs, **gen_kwargs)

            gen = out[0][inputs["input_ids"].shape[1]:]
            raw = tokenizer.decode(gen, skip_special_tokens=False)

            # Primary extraction = text after </think> (exactly how the GRPO
            # model was rewarded). The *untrained* base model frequently never
            # emits our trained </think> tag and answers inside the reasoning;
            # strict extraction would score those as empty and unfairly bias
            # the base-vs-grpo comparison. So when the tag is absent (or yields
            # nothing) we fall back to the full completion and judge ANSWER
            # CONTENT instead of tag compliance. grpo_<V> almost always emits
            # </think>, so this only affects the baseline. `think_closed` +
            # `raw_completion` make the strict reading fully recoverable
            # offline without re-running inference.
            think_closed = "</think>" in raw
            answer = _extract_final_answer(raw)
            if not think_closed or not answer:
                answer = raw
            for t in ("<think>", "</think>", "<|im_end|>", "<|endoftext|>"):
                answer = answer.replace(t, "")
            answer = answer.strip()

            record = {
                "id": sid,
                "variant": args.variant,
                "model_name": model_name,
                "split_name": row.get("split_name"),
                # Generic field names (variant is captured separately above);
                # a dedicated judge for this eval reads these:
                "final_question": str(question),
                "ground_truth": str(gt),
                "model_answer": answer,
                "think_closed": bool(think_closed),
                "raw_completion": raw,
                "mode": "image+text",
            }
        except Exception as e:
            print(f"[{model_name}/{args.variant}] error on id={sid}: {e}")
            continue

        results.append(record)
        done_ids.add(sid)
        n_new += 1
        if n_new % 10 == 0:
            with open(out_file, "w") as f:
                json.dump(results, f, indent=2)
            print(f"[{model_name}/{args.variant}] saved {len(results)} "
                  f"(+{n_new} new)")

    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)

    n_total = len(results)
    n_open = sum(1 for r in results if not r.get("think_closed"))
    n_empty = sum(1 for r in results if not r.get("model_answer"))
    print(
        f"[{model_name}/{args.variant}] DONE: {n_total} records ({n_new} new) "
        f"-> {out_file} | no </think> (used full-completion fallback): "
        f"{n_open}/{n_total} | still-empty: {n_empty}"
    )


if __name__ == "__main__":
    main()
