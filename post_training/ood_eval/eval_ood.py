#!/usr/bin/env python
"""Evaluate base Qwen3.5-4B or a GRPO LoRA adapter on the OOD eval set.

OOD counterpart of ``../eval_post_training.py``. The OOD set
``yobro4619/vlm_ood_eval`` is a single fixed **open-ended** dataset (200 rows:
``question`` / ``ground_truth`` / ``source`` / ``category``), so — unlike the
in-distribution eval — there is **no per-variant question column**. Here
``--variant`` only selects WHICH grpo adapter to load; every model runs on the
same 200-sample set.

We reuse the in-distribution eval's **verified inference path**: model load,
prompt (``build_messages`` + ``SYSTEM_PROMPT``), greedy decode, and the
``</think>`` lenient-fallback extraction are identical to
``../eval_post_training.py`` (imported where possible, the inline block copied
verbatim) so base-vs-grpo is apples-to-apples. Output sets ``split_name =
category`` so the existing ``../llm_judge.py`` scores it unchanged with a
per-category breakdown (incl. the ``vilp`` probe slice).

Usage:
    python eval_ood.py --mode base_model
    python eval_ood.py --mode grpo --variant base
    python eval_ood.py --mode grpo --variant direct --limit 3   # smoke
"""
import argparse
import json
import os
import sys

# eval_ood.py lives in post_training/ood_eval/; put post_training/ on the path so
# we can import the in-distribution eval's reusable pieces (+ rewards).
_OOD_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT = os.path.dirname(_OOD_DIR)
sys.path.insert(0, _PARENT)

# Import eval_post_training FIRST — its module top does `import unsloth` (which
# MUST precede transformers/trl) and fires the idempotent M-RoPE patch at import.
import eval_post_training as ept                      # noqa: E402
from rewards import _extract_final_answer             # noqa: E402

import torch                                          # noqa: E402
from datasets import load_dataset                     # noqa: E402
from peft import PeftModel                            # noqa: E402
from tqdm import tqdm                                 # noqa: E402
from unsloth import FastVisionModel                   # noqa: E402

OOD_REPO = "yobro4619/vlm_ood_eval"
VARIANTS = ["base", "subques", "chat", "direct"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Eval base/grpo on the OOD set")
    p.add_argument("--mode", required=True, choices=["base_model", "grpo"])
    p.add_argument("--variant", default=None, choices=VARIANTS,
                   help="grpo mode only: which adapter to load (NOT the questions)")
    p.add_argument("--adapter", default=None,
                   help="grpo mode only: explicit adapter path/HF id (overrides auto)")
    p.add_argument("--max_new_tokens", type=int, default=2048)
    p.add_argument("--limit", type=int, default=None, help="smoke test: first N rows")
    p.add_argument("--output_dir", default=os.path.join(_OOD_DIR, "results"))
    p.add_argument("--hf_token", default=os.environ.get("HF_TOKEN"))
    p.add_argument("--ood_repo", default=OOD_REPO)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    if args.mode == "grpo" and not args.variant:
        raise SystemExit("--variant is required in grpo mode (it selects the adapter)")

    if args.mode == "base_model":
        model_name = "qwen3_5_4b_base"
        out_name = "qwen3_5_4b_base_ood.json"
    else:
        model_name = f"qwen3_5_4b_grpo_{args.variant}"
        out_name = f"qwen3_5_4b_grpo_{args.variant}_ood.json"

    os.makedirs(args.output_dir, exist_ok=True)
    out_file = os.path.join(args.output_dir, out_name)

    # Resolve the adapter BEFORE the (slow) model load so a missing adapter fails fast.
    adapter_ref = None
    if args.mode == "grpo":
        adapter_ref = ept.resolve_adapter(args.variant, args.hf_token, args.adapter)

    # ---- OOD dataset (single fixed open-ended split) --------------------
    ds = load_dataset(args.ood_repo, split="train", token=args.hf_token)
    if args.limit is not None:
        ds = ds.select(range(min(args.limit, len(ds))))
    print(f"[{model_name}] OOD rows: {len(ds)} ({args.ood_repo}) -> {out_file}")

    # ---- resume support --------------------------------------------------
    results: list[dict] = []
    done_ids: set[str] = set()
    if os.path.isfile(out_file):
        try:
            with open(out_file) as f:
                results = json.load(f)
            done_ids = {str(r.get("id")) for r in results}
            print(f"[{model_name}] resuming: {len(done_ids)} already done")
        except Exception:
            results, done_ids = [], set()

    # ---- model (identical load path to ../eval_post_training.py) --------
    model, tokenizer = FastVisionModel.from_pretrained(
        model_name=ept.MODEL_ID,
        max_seq_length=ept.MAX_SEQ_LENGTH,
        load_in_4bit=True,
        fast_inference=False,
    )
    if adapter_ref is not None:
        model = PeftModel.from_pretrained(model, adapter_ref, token=args.hf_token)
    FastVisionModel.for_inference(model)

    tok = getattr(tokenizer, "tokenizer", tokenizer)
    pad_id = getattr(tok, "eos_token_id", None)
    gen_kwargs = dict(max_new_tokens=args.max_new_tokens, do_sample=False, use_cache=True)
    if pad_id is not None:
        gen_kwargs["pad_token_id"] = pad_id

    # ---- inference loop -------------------------------------------------
    n_new = 0
    for row in tqdm(ds, total=len(ds), desc=model_name):
        sid = str(row.get("id"))
        if sid in done_ids:
            continue
        try:
            img = row["image"]
            if img.mode != "RGB":
                img = img.convert("RGB")
            img = img.resize(ept.IMAGE_SIZE)

            question = row["question"]
            gt = row["ground_truth"]

            input_text = tokenizer.apply_chat_template(
                ept.build_messages(question), add_generation_prompt=True
            )
            inputs = tokenizer(
                img, input_text, add_special_tokens=False, return_tensors="pt"
            ).to(model.device)

            with torch.inference_mode():
                out = model.generate(**inputs, **gen_kwargs)

            gen = out[0][inputs["input_ids"].shape[1]:]
            raw = tokenizer.decode(gen, skip_special_tokens=False)

            # </think> lenient fallback — VERBATIM from ../eval_post_training.py.
            # The untrained base model often never emits the GRPO-trained </think>
            # and answers inside the reasoning; strict extraction would score those
            # empty and unfairly bias base-vs-grpo. So when the tag is absent (or
            # yields nothing) we fall back to the full completion and judge ANSWER
            # CONTENT, not tag compliance. grpo_<V> almost always closes </think>,
            # so the fallback only affects the baseline. think_closed +
            # raw_completion keep the strict reading recoverable offline.
            think_closed = "</think>" in raw
            answer = _extract_final_answer(raw)
            if not think_closed or not answer:
                answer = raw
            for t in ("<think>", "</think>", "<|im_end|>", "<|endoftext|>"):
                answer = answer.replace(t, "")
            answer = answer.strip()

            record = {
                "id": sid,
                "model_name": model_name,
                "variant": args.variant,            # which adapter (grpo) or None (base)
                "split_name": row.get("category"),  # = category → llm_judge breaks down per OOD field
                "category": row.get("category"),
                "source": row.get("source"),
                "final_question": str(question),
                "ground_truth": str(gt),
                "model_answer": answer,
                "think_closed": bool(think_closed),
                "raw_completion": raw,
                "mode": "image+text",
            }
        except Exception as e:
            print(f"[{model_name}] error on id={sid}: {e}")
            continue

        results.append(record)
        done_ids.add(sid)
        n_new += 1
        if n_new % 10 == 0:
            with open(out_file, "w") as f:
                json.dump(results, f, indent=2)
            print(f"[{model_name}] saved {len(results)} (+{n_new} new)")

    with open(out_file, "w") as f:
        json.dump(results, f, indent=2)

    n_total = len(results)
    n_open = sum(1 for r in results if not r.get("think_closed"))
    n_empty = sum(1 for r in results if not r.get("model_answer"))
    print(f"[{model_name}] DONE: {n_total} records ({n_new} new) -> {out_file} | "
          f"no </think> fallback: {n_open}/{n_total} | still-empty: {n_empty}")


if __name__ == "__main__":
    main()
