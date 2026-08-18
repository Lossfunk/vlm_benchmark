#!/usr/bin/env python
"""LLM-as-judge evaluation for the eval_suite output JSONs.

Loads a judge model (default: Qwen/Qwen3-14B) and semantically compares
each model_response against its ground_truth for all 5 question types.
Adds ``{prefix}_llm_acc`` fields (0 or 1) to each entry in-place and
saves the result as ``*_evaluated.json``.

Supports:
  --directory   Process all eval_*.json files in a directory (default: results/)
  --file        Process a single JSON file
  --model       Judge model (default: Qwen/Qwen3-14B)
  --resume      Skip entries that already have _llm_acc fields
  --exclude-evaluated  Skip files ending in _evaluated.json

Usage:
  python llm_judge.py --directory results/
  python llm_judge.py --file results/eval_internvl_with_image.json
  python llm_judge.py --directory results/ --model Qwen/Qwen3-8B
"""

import os
import sys
import json
import glob
import argparse
from collections import defaultdict

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

# The 5 question-type prefixes (must match common.py QUESTION_TYPES)
PREFIXES = ["base", "final_base", "final_subques", "final_chat", "final_direct"]


# ──────────────────────────────────────────────
# Judge model
# ──────────────────────────────────────────────

def load_judge_model(model_name: str, device: str = None):
    """Load the judge LLM and tokenizer."""
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"Loading judge model: {model_name} on {device} ...")

    tokenizer = AutoTokenizer.from_pretrained(
        model_name, trust_remote_code=True
    )

    model_kwargs = {"trust_remote_code": True}
    if device == "cuda":
        model_kwargs["torch_dtype"] = "auto"
        model_kwargs["device_map"] = "auto"
    else:
        model_kwargs["torch_dtype"] = torch.float32

    model = AutoModelForCausalLM.from_pretrained(model_name, **model_kwargs)

    if device == "cpu":
        model = model.to(device)

    print(f"Judge model loaded on {next(model.parameters()).device}")
    return model, tokenizer


# ──────────────────────────────────────────────
# Evaluation logic
# ──────────────────────────────────────────────

def evaluate_pair(model, tokenizer, ground_truth: str, predicted: str) -> str:
    """Ask the judge model whether two answers are equivalent. Returns 'Yes' or 'No'."""
    prompt = f"""You are an expert evaluator comparing answers for accuracy.

EVALUATION CRITERIA:
1. For factual answers (numbers, dates, names): Must match exactly or be semantically equivalent
2. For descriptive answers: Check semantic similarity, key concepts, and factual accuracy
3. For yes/no questions: Both answers must have the same conclusion
4. Respond with ONLY "Yes" or "No" based on whether the groundtruth and predicted answers are the same or equivalent.

INPUT:
Groundtruth: {ground_truth}
Predicted: {predicted}

OUTPUT: """

    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
        enable_thinking=False,
    )
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

    with torch.no_grad():
        generated_ids = model.generate(
            **model_inputs,
            max_new_tokens=50,
            temperature=0.0,
            top_p=1.0,
            do_sample=False,
        )

    output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist()

    # Skip thinking tokens if present (</think> = 151668 for Qwen)
    try:
        index = len(output_ids) - output_ids[::-1].index(151668)
    except ValueError:
        index = 0

    content = tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip()
    return _parse_yes_no(content)


def _parse_yes_no(content: str) -> str:
    """Robustly extract Yes/No from the judge's response."""
    if "Output:" in content:
        output_part = content.split("Output:")[-1].strip()
        if output_part.lower().startswith("yes"):
            return "Yes"
        if output_part.lower().startswith("no"):
            return "No"

    cl = content.lower()
    if "yes" in cl and "no" not in cl:
        return "Yes"
    if "no" in cl and "yes" not in cl:
        return "No"
    if cl.strip().startswith("yes"):
        return "Yes"
    if cl.strip().startswith("no"):
        return "No"

    first_word = content.strip().split()[0] if content.strip() else "No"
    return first_word


# ──────────────────────────────────────────────
# File processing
# ──────────────────────────────────────────────

def _entry_is_evaluated(entry: dict) -> bool:
    """Check if all 5 _llm_acc fields are already present."""
    return all(f"{p}_llm_acc" in entry for p in PREFIXES)


def process_json_file(
    filepath: str,
    model,
    tokenizer,
    resume: bool = True,
    checkpoint_every: int = 10,
) -> dict:
    """Evaluate one result JSON file and save *_evaluated.json alongside it.

    Returns a summary dict with per-prefix accuracy.
    """
    print(f"\nProcessing: {filepath}")
    with open(filepath, "r") as f:
        data = json.load(f)
    print(f"  {len(data)} entries loaded.")

    # Determine output path
    base, ext = os.path.splitext(filepath)
    if base.endswith("_evaluated"):
        output_path = filepath  # already an evaluated file, overwrite
    else:
        output_path = f"{base}_evaluated{ext}"

    # Counters
    stats = {p: {"correct": 0, "total": 0} for p in PREFIXES}
    skipped = 0
    errors = 0

    for i, entry in enumerate(tqdm(data, desc=os.path.basename(filepath))):
        # Resume: skip already-evaluated entries
        if resume and _entry_is_evaluated(entry):
            skipped += 1
            for p in PREFIXES:
                if entry.get(f"{p}_llm_acc") is not None:
                    stats[p]["total"] += 1
                    stats[p]["correct"] += entry[f"{p}_llm_acc"]
            continue

        for p in PREFIXES:
            gt_key = f"{p}_ground_truth"
            resp_key = f"{p}_model_response"
            acc_key = f"{p}_llm_acc"

            gt = str(entry.get(gt_key, "")).strip()
            resp = str(entry.get(resp_key, "")).strip()

            # Skip empty / error responses
            if not gt or not resp or resp.startswith("ERROR"):
                entry[acc_key] = 0
                stats[p]["total"] += 1
                continue

            try:
                verdict = evaluate_pair(model, tokenizer, gt, resp)
                acc = 1 if verdict.strip().lower() == "yes" else 0
            except Exception as e:
                print(f"  Error evaluating entry {i}, prefix {p}: {e}")
                acc = 0
                errors += 1

            entry[acc_key] = acc
            stats[p]["total"] += 1
            stats[p]["correct"] += acc

        # Checkpoint save
        if (i + 1) % checkpoint_every == 0:
            _atomic_save(data, output_path)

    # Final save
    _atomic_save(data, output_path)

    # Build summary
    summary = {
        "file": os.path.basename(filepath),
        "output_file": output_path,
        "total_entries": len(data),
        "skipped_resumed": skipped,
        "errors": errors,
    }
    for p in PREFIXES:
        t = stats[p]["total"]
        c = stats[p]["correct"]
        summary[f"{p}_accuracy"] = c / t if t > 0 else 0.0
        summary[f"{p}_correct"] = c
        summary[f"{p}_total"] = t

    _print_file_summary(summary)
    return summary


def _atomic_save(data: list, filepath: str):
    """Write JSON atomically via temp file + rename."""
    import tempfile
    dir_name = os.path.dirname(filepath) or "."
    fd, tmp = tempfile.mkstemp(dir=dir_name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(tmp, filepath)
    except Exception:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def _print_file_summary(summary: dict):
    """Print per-prefix accuracy for one file."""
    print(f"\n  Results for {summary['file']}:")
    print(f"    Entries: {summary['total_entries']}  |  Skipped (resumed): {summary['skipped_resumed']}  |  Errors: {summary['errors']}")
    for p in PREFIXES:
        acc = summary[f"{p}_accuracy"]
        c = summary[f"{p}_correct"]
        t = summary[f"{p}_total"]
        print(f"    {p:<20s}  {acc:.4f}  ({c}/{t})")


# ──────────────────────────────────────────────
# Aggregated summary across files
# ──────────────────────────────────────────────

def print_overall_summary(summaries: list):
    """Print a table aggregating accuracy across all files."""
    if not summaries:
        return

    print("\n" + "=" * 90)
    print("OVERALL SUMMARY ACROSS ALL FILES")
    print("=" * 90)

    col_w = 14
    header = f"{'File':<55}" + "".join(f"{p:<{col_w}}" for p in PREFIXES)
    print(header)
    print("-" * len(header))

    overall = {p: {"correct": 0, "total": 0} for p in PREFIXES}

    for s in summaries:
        row = f"{s['file']:<55}"
        for p in PREFIXES:
            acc = s[f"{p}_accuracy"]
            row += f"{acc:<{col_w}.4f}"
            overall[p]["correct"] += s[f"{p}_correct"]
            overall[p]["total"] += s[f"{p}_total"]
        print(row)

    print("-" * len(header))
    row = f"{'OVERALL':<55}"
    for p in PREFIXES:
        c, t = overall[p]["correct"], overall[p]["total"]
        acc = c / t if t > 0 else 0.0
        row += f"{acc:<{col_w}.4f}"
    print(row)
    print("=" * 90)

    # Also print per-split-name breakdown if we can load a sample file
    _print_split_breakdown(summaries)


def _print_split_breakdown(summaries: list):
    """Load evaluated JSONs and print per-split_name accuracy."""
    # Gather all entries from evaluated files
    all_entries = []
    for s in summaries:
        path = s.get("output_file", "")
        if os.path.exists(path):
            try:
                with open(path) as f:
                    all_entries.extend(json.load(f))
            except Exception:
                pass

    if not all_entries:
        return

    # Group by (model_name, split_name)
    models = sorted(set(e.get("model_name", "?") for e in all_entries))

    for model_name in models:
        model_entries = [e for e in all_entries if e.get("model_name") == model_name]
        splits = sorted(set(e.get("split_name", "?") for e in model_entries))

        print(f"\n{'─' * 90}")
        print(f"Per-category breakdown: {model_name}")
        print(f"{'─' * 90}")

        col_w = 14
        header = f"{'Category':<35}" + "".join(f"{p:<{col_w}}" for p in PREFIXES) + f"{'Samples':<10}"
        print(header)
        print("-" * len(header))

        overall = {p: {"c": 0, "t": 0} for p in PREFIXES}
        for split in splits:
            split_entries = [e for e in model_entries if e.get("split_name") == split]
            row = f"{split:<35}"
            for p in PREFIXES:
                acc_key = f"{p}_llm_acc"
                vals = [e.get(acc_key, 0) for e in split_entries if acc_key in e]
                c = sum(vals)
                t = len(vals)
                acc = c / t if t > 0 else 0.0
                row += f"{acc:<{col_w}.4f}"
                overall[p]["c"] += c
                overall[p]["t"] += t
            row += f"{len(split_entries):<10}"
            print(row)

        print("-" * len(header))
        row = f"{'OVERALL':<35}"
        for p in PREFIXES:
            c, t = overall[p]["c"], overall[p]["t"]
            acc = c / t if t > 0 else 0.0
            row += f"{acc:<{col_w}.4f}"
        row += f"{len(model_entries):<10}"
        print(row)


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="LLM-as-judge evaluation for eval_suite result JSONs"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--directory", type=str,
        help="Directory containing eval_*.json files to evaluate",
    )
    group.add_argument(
        "--file", type=str,
        help="Single JSON file to evaluate",
    )
    parser.add_argument(
        "--model", type=str, default="Qwen/Qwen3-14B",
        help="Judge model name (default: Qwen/Qwen3-14B)",
    )
    parser.add_argument(
        "--device", choices=["cuda", "cpu"], default=None,
        help="Device (default: auto-detect)",
    )
    parser.add_argument(
        "--no-resume", action="store_true",
        help="Re-evaluate all entries (don't skip already-evaluated ones)",
    )
    parser.add_argument(
        "--exclude-evaluated", action="store_true",
        help="Skip files ending in _evaluated.json",
    )
    parser.add_argument(
        "--checkpoint-every", type=int, default=10,
        help="Save checkpoint every N entries (default: 10)",
    )
    parser.add_argument(
        "--pattern", type=str, default="eval_*.json",
        help="Glob pattern for JSON files (default: eval_*.json)",
    )
    args = parser.parse_args()

    # Collect files to process
    if args.file:
        if not os.path.exists(args.file):
            print(f"Error: file not found: {args.file}")
            sys.exit(1)
        json_files = [args.file]
    else:
        if not os.path.isdir(args.directory):
            print(f"Error: directory not found: {args.directory}")
            sys.exit(1)
        json_files = sorted(glob.glob(os.path.join(args.directory, args.pattern)))
        if args.exclude_evaluated:
            json_files = [f for f in json_files if not f.endswith("_evaluated.json")]

    if not json_files:
        print("No JSON files found to process.")
        sys.exit(0)

    print(f"Files to evaluate: {len(json_files)}")
    for f in json_files:
        print(f"  {os.path.basename(f)}")

    # Load judge model
    model, tokenizer = load_judge_model(args.model, device=args.device)

    # Process each file
    summaries = []
    for idx, filepath in enumerate(json_files, 1):
        print(f"\n[{idx}/{len(json_files)}] {os.path.basename(filepath)}")
        try:
            summary = process_json_file(
                filepath, model, tokenizer,
                resume=not args.no_resume,
                checkpoint_every=args.checkpoint_every,
            )
            summaries.append(summary)
        except Exception as e:
            print(f"  Error: {e}")
            continue

    # Overall summary
    print_overall_summary(summaries)
    print("\nEvaluated files saved with '_evaluated.json' suffix.")


if __name__ == "__main__":
    main()
