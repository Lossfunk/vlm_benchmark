"""
Accuracy summary for eval_suite evaluated JSON files.

Reads all *_evaluated.json files from results/ and produces:
  - stdout table: per-model accuracy for each question prefix × split_name
  - accuracy_summary.csv: wide-format CSV (one row per model)
  - accuracy_summary.json: detailed per-model, per-split breakdown

Usage:
    python accuracy_summary.py
    python accuracy_summary.py --directory /path/to/results
    python accuracy_summary.py --output_csv my_results.csv
"""

import json
import os
import glob
import argparse
import csv
from collections import defaultdict

PREFIXES = ["base", "final_base", "final_subques", "final_chat", "final_direct"]

SPLITS = [
    "OCR",
    "chart_graphic_understanding",
    "common_sense_and_physics",
    "spatial_and_scene_reasoning",
    "visual_reasoning",
    "visual_math_reasoning",
]

DEFAULT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def process_file(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not data:
        print(f"  SKIP (empty): {os.path.basename(filepath)}")
        return None

    # Check judge fields present
    missing = [p for p in PREFIXES if f"{p}_llm_acc" not in data[0]]
    if missing:
        print(f"  SKIP (missing judge fields {missing}): {os.path.basename(filepath)}")
        return None

    model_name = data[0].get("model_name", os.path.basename(filepath))
    mode = data[0].get("mode", "unknown")

    # split → prefix → {correct, total}
    stats = defaultdict(lambda: {p: {"correct": 0, "total": 0} for p in PREFIXES})

    for entry in data:
        split = entry.get("split_name", "unknown")
        for p in PREFIXES:
            acc = entry.get(f"{p}_llm_acc", 0)
            stats[split][p]["correct"] += acc
            stats[split][p]["total"] += 1

    # Build result structure
    split_accs = {}
    for split, pdata in stats.items():
        split_accs[split] = {}
        for p in PREFIXES:
            n = pdata[p]["total"]
            split_accs[split][p] = {
                "accuracy": round(pdata[p]["correct"] / n, 4) if n else 0,
                "correct": pdata[p]["correct"],
                "total": n,
            }

    # Overall per prefix
    overall = {}
    for p in PREFIXES:
        total = sum(stats[s][p]["total"] for s in stats)
        correct = sum(stats[s][p]["correct"] for s in stats)
        overall[p] = round(correct / total, 4) if total else 0

    return {
        "filename": os.path.basename(filepath),
        "model_name": model_name,
        "mode": mode,
        "total_entries": len(data),
        "overall": overall,
        "split_accuracies": split_accs,
    }


def print_table(all_results):
    prefix_labels = {
        "base": "base",
        "final_base": "f_base",
        "final_subques": "f_subq",
        "final_chat": "f_chat",
        "final_direct": "f_dir",
    }
    col_w = 48
    p_w = 7

    # Header
    print("\n" + "=" * 120)
    print("ACCURACY SUMMARY (per model, per question type)")
    print("Overall accuracies across all splits")
    print("=" * 120)

    hdr = f"{'Model/File':<{col_w}}"
    for p in PREFIXES:
        hdr += f"  {prefix_labels[p]:>{p_w}}"
    print(hdr)
    print("-" * 120)

    for r in all_results:
        row = f"{r['filename']:<{col_w}}"
        for p in PREFIXES:
            row += f"  {r['overall'][p]:>{p_w}.4f}"
        print(row)

    # Per-split breakdown
    for split in SPLITS:
        print(f"\n--- {split} ---")
        hdr2 = f"{'Model/File':<{col_w}}"
        for p in PREFIXES:
            hdr2 += f"  {prefix_labels[p]:>{p_w}}"
        print(hdr2)
        print("-" * 100)
        for r in all_results:
            row = f"{r['filename']:<{col_w}}"
            for p in PREFIXES:
                val = r["split_accuracies"].get(split, {}).get(p, {}).get("accuracy", float("nan"))
                row += f"  {val:>{p_w}.4f}"
            print(row)


def save_csv(all_results, csv_path):
    if not all_results:
        return

    rows = []
    for r in all_results:
        row = {
            "filename": r["filename"],
            "model_name": r["model_name"],
            "mode": r["mode"],
            "total_entries": r["total_entries"],
        }
        # Overall per prefix
        for p in PREFIXES:
            row[f"overall_{p}_acc"] = r["overall"][p]

        # Per split per prefix
        for split in SPLITS:
            split_short = split[:20]
            for p in PREFIXES:
                val = r["split_accuracies"].get(split, {}).get(p, {}).get("accuracy", "")
                row[f"{split_short}_{p}_acc"] = val

        rows.append(row)

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nCSV saved to: {csv_path}")


def main():
    parser = argparse.ArgumentParser(description="Accuracy summary for eval_suite results")
    parser.add_argument("--directory", default=DEFAULT_DIR,
                        help=f"Directory with *_evaluated.json files (default: {DEFAULT_DIR})")
    parser.add_argument("--output_csv", default=None,
                        help="Output CSV path (default: <directory>/accuracy_summary.csv)")
    parser.add_argument("--output_json", default=None,
                        help="Output JSON path (default: <directory>/accuracy_summary.json)")
    args = parser.parse_args()

    if not os.path.isdir(args.directory):
        print(f"Error: not a directory: {args.directory}")
        return

    json_files = sorted(glob.glob(os.path.join(args.directory, "*_evaluated.json")))
    if not json_files:
        print(f"No *_evaluated.json files found in {args.directory}")
        return

    print(f"Found {len(json_files)} evaluated file(s)")

    all_results = []
    for fp in json_files:
        try:
            result = process_file(fp)
            if result:
                all_results.append(result)
        except Exception as e:
            print(f"  ERROR in {os.path.basename(fp)}: {e}")

    if not all_results:
        print("No results to display.")
        return

    all_results.sort(key=lambda r: r["filename"])
    print_table(all_results)

    csv_path = args.output_csv or os.path.join(args.directory, "accuracy_summary.csv")
    json_path = args.output_json or os.path.join(args.directory, "accuracy_summary.json")

    save_csv(all_results, csv_path)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"JSON saved to: {json_path}")

    print(f"\nDone. {len(all_results)} model(s) summarized.")


if __name__ == "__main__":
    main()
