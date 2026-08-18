"""LLM-as-judge for the post-training eval JSONs in ``post_training/eval_results/``.

Adapted from ``../model_running/llm_judge_direct.py`` — same Qwen3-14B judge,
prompt, Yes/No parsing, and resume behavior — but for the **generic** schema
emitted by ``eval_post_training.py`` (no ``_direct`` suffix):

    predicted    <- entry["model_answer"]
    groundtruth  <- entry["ground_truth"]
    verdict      -> entry["llm_acc"]   (0/1, written in place)

Each file is one (model, variant) config, so its overall ``llm_acc`` is that
config's accuracy on the 100-sample test split; the per-file summary also
breaks it down by ``split_name`` (category). Resuming: rows that already have
``llm_acc`` are skipped.

Note: the judge scores whatever is in ``model_answer`` (i.e. the lenient,
``</think>``-fallback answer). The strict reading stays recoverable from
``raw_completion`` + ``think_closed`` if you ever want to re-judge it.

Usage:
    python llm_judge.py                                   # judges eval_results/*.json
    python llm_judge.py --directory eval_results --hf-token $HF_TOKEN
    python llm_judge.py --files qwen3_5_4b_grpo_base.json
"""

import argparse
import glob
import json
import os
from collections import defaultdict

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

PRED_KEY = "model_answer"
GT_KEY = "ground_truth"
ACC_KEY = "llm_acc"

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_THINK_CLOSE_ID = 151668  # Qwen3 </think> token id


def evaluate_pair(model, tokenizer, groundtruth: str, predicted: str) -> str:
    """Ask the judge model if two answers are equivalent. Returns 'Yes'/'No'.

    Verbatim from llm_judge_direct.py:evaluate_pair (same prompt + parsing).
    """
    prompt = f"""You are an expert evaluator comparing answers for accuracy.

EVALUATION CRITERIA:
1. For factual answers (numbers, dates, names): Must match exactly or be semantically equivalent
2. For descriptive answers: Check semantic similarity, key concepts, and factual accuracy
3. For yes/no questions: Both answers must have the same conclusion
4. Respond with ONLY "Yes" or "No" based on whether the groundtruth and predicted answers are the same or equivalent.

INPUT:
Groundtruth: {groundtruth}
Predicted: {predicted}

OUTPUT: """

    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=50,
        temperature=0.0,
        top_p=1.0,
        do_sample=False,
    )

    output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()

    # Skip over any <think>...</think> block the judge itself may emit.
    try:
        index = len(output_ids) - output_ids[::-1].index(_THINK_CLOSE_ID)
    except ValueError:
        index = 0

    content = tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip()

    if "Output:" in content:
        part = content.split("Output:")[-1].strip()
        if part.lower().startswith("yes"):
            return "Yes"
        elif part.lower().startswith("no"):
            return "No"

    cl = content.lower()
    if cl.strip().startswith("yes"):
        return "Yes"
    if cl.strip().startswith("no"):
        return "No"
    if "yes" in cl and "no" not in cl:
        return "Yes"
    if "no" in cl and "yes" not in cl:
        return "No"

    return content.strip().split()[0] if content.strip() else "No"


def process_file(filepath: str, model, tokenizer) -> dict:
    """Score one eval JSON in-place, adding ``llm_acc`` to each row."""
    print(f"\nLoading: {filepath}")
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"  {len(data)} entries")

    correct = 0
    total = 0
    skipped = 0
    errors = 0
    by_split: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # split -> [correct, total]

    for i, entry in enumerate(tqdm(data, desc=os.path.basename(filepath))):
        split = entry.get("split_name", "unknown")

        if ACC_KEY in entry:  # resume: already judged
            acc = entry.get(ACC_KEY, 0)
            correct += acc
            by_split[split][0] += acc
            by_split[split][1] += 1
            total += 1
            skipped += 1
            continue

        groundtruth = entry.get(GT_KEY, "")
        predicted = entry.get(PRED_KEY, "")
        try:
            verdict = evaluate_pair(model, tokenizer, groundtruth, predicted)
            entry[ACC_KEY] = 1 if verdict.lower() == "yes" else 0
        except Exception as e:
            print(f"  Error on entry {i}: {e}")
            entry.setdefault(ACC_KEY, 0)
            errors += 1

        acc = entry[ACC_KEY]
        correct += acc
        by_split[split][0] += acc
        by_split[split][1] += 1
        total += 1

        if (i + 1) % 50 == 0:
            with open(filepath, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2, ensure_ascii=False)
            run_acc = correct / total if total else 0
            tqdm.write(f"  Checkpoint [{i+1}/{len(data)}] acc={run_acc:.3f}")

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    acc = correct / total if total else 0
    print(f"  llm_acc: {acc:.4f} ({correct}/{total})  "
          f"[new={total - skipped} resumed={skipped} errors={errors}]")
    for split in sorted(by_split):
        c, t = by_split[split]
        print(f"    {split:<32} {c/t:.4f} ({c}/{t})")

    return {
        "file": os.path.basename(filepath),
        "variant": data[0].get("variant") if data else None,
        "model_name": data[0].get("model_name") if data else None,
        "total": total,
        "newly_evaluated": total - skipped,
        "skipped_resumed": skipped,
        "errors": errors,
        "llm_acc": acc,
        "correct": correct,
        "by_split": {s: {"acc": c / t if t else 0, "correct": c, "total": t}
                     for s, (c, t) in by_split.items()},
    }


def main():
    parser = argparse.ArgumentParser(
        description="LLM-as-judge for post-training eval JSONs (generic schema)"
    )
    parser.add_argument(
        "--directory",
        default=os.path.join(_SCRIPT_DIR, "eval_results"),
        help="Directory containing eval JSON files (default: ./eval_results)",
    )
    parser.add_argument(
        "--model",
        default="Qwen/Qwen3-14B",
        help="HuggingFace judge model (default: Qwen/Qwen3-14B)",
    )
    parser.add_argument("--hf-token", default=os.environ.get("HF_TOKEN"))
    parser.add_argument(
        "--files",
        nargs="+",
        help="Specific filenames (relative to --directory). Default: all *.json.",
    )
    args = parser.parse_args()

    if args.files:
        json_files = [os.path.join(args.directory, f) for f in args.files]
    else:
        json_files = sorted(glob.glob(os.path.join(args.directory, "*.json")))
    # Don't try to judge a summary file the aggregator might drop here.
    json_files = [f for f in json_files
                  if os.path.basename(f) not in ("accuracy_summary.json",)]

    if not json_files:
        print(f"No JSON files found in {args.directory}")
        return

    print(f"Files to process: {len(json_files)}")
    for f in json_files:
        print(f"  {os.path.basename(f)}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\nLoading judge model: {args.model} on {device}")

    tok_kwargs = {"trust_remote_code": True}
    model_kwargs = {"trust_remote_code": True}
    if args.hf_token:
        tok_kwargs["token"] = args.hf_token
        model_kwargs["token"] = args.hf_token
    if device == "cuda":
        model_kwargs["torch_dtype"] = "auto"
        model_kwargs["device_map"] = "auto"
    else:
        model_kwargs["torch_dtype"] = torch.float32

    tokenizer = AutoTokenizer.from_pretrained(args.model, **tok_kwargs)
    model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)
    if device == "cpu":
        model = model.to(device)
    print(f"Judge model loaded on: {next(model.parameters()).device}")

    all_results = []
    for filepath in json_files:
        if not os.path.exists(filepath):
            print(f"File not found, skipping: {filepath}")
            continue
        try:
            all_results.append(process_file(filepath, model, tokenizer))
        except Exception as e:
            print(f"Error processing {filepath}: {e}")

    print("\n" + "=" * 70)
    print("SUMMARY (overall llm_acc per config)")
    print("=" * 70)
    for r in sorted(all_results, key=lambda x: (x["model_name"] or "", x["variant"] or "")):
        print(f"{r['file']:<40} {r['llm_acc']:.4f} ({r['correct']}/{r['total']})"
              f"  new={r['newly_evaluated']} resumed={r['skipped_resumed']} errors={r['errors']}")


if __name__ == "__main__":
    main()
