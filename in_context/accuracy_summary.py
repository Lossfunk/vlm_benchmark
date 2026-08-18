"""
Accuracy summary for in_context_files_final evaluated JSON files.

Reads all incontext_*_evaluated.json files from results/ and produces:
  - stdout table: per-(model × scenario) accuracy for each question prefix × split_name
  - incontext_accuracy_summary.csv: wide-format CSV (one row per model × scenario)
  - incontext_accuracy_summary.json: detailed per-model, per-scenario breakdown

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

PREFIXES = ["final_base", "final_subques", "final_chat"]

SPLITS = [
    "OCR",
    "chart_graphic_understanding",
    "common_sense_and_physics",
    "spatial_and_scene_reasoning",
    "visual_reasoning",
    "visual_math_reasoning",
]

SCENARIO_NAMES = ("base", "subquestions", "new_subquestions")

DEFAULT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


def parse_filename(filename: str):
    """Parse ``incontext_{scenario}_{sanitized_model}_{mode}_evaluated.json``.

    Returns (scenario, sanitized_model, mode) or None if filename doesn't match.
    """
    base = os.path.basename(filename)
    if base.endswith("_evaluated.json"):
        base = base[: -len("_evaluated.json")]
    elif base.endswith(".json"):
        base = base[: -len(".json")]
    else:
        return None

    if not base.startswith("incontext_"):
        return None
    remainder = base[len("incontext_"):]  # {scenario}_{model}_{mode}

    # Scenario must be one of the known tokens — longest match first so
    # "new_subquestions" is matched before "subquestions".
    matched_scenario = None
    for s in sorted(SCENARIO_NAMES, key=len, reverse=True):
        prefix = s + "_"
        if remainder.startswith(prefix):
            matched_scenario = s
            remainder = remainder[len(prefix):]
            break
    if matched_scenario is None:
        return None

    # Mode is the trailing suffix
    if remainder.endswith("_with_image"):
        mode = "with_image"
        model = remainder[: -len("_with_image")]
    elif remainder.endswith("_no_image"):
        mode = "no_image"
        model = remainder[: -len("_no_image")]
    else:
        return None

    return matched_scenario, model, mode


def process_file(filepath):
    with open(filepath, "r", encoding="utf-8") as f:
        data = json.load(f)

    if not data:
        print(f"  SKIP (empty): {os.path.basename(filepath)}")
        return None

    missing = [p for p in PREFIXES if f"{p}_llm_acc" not in data[0]]
    if missing:
        print(f"  SKIP (missing judge fields {missing}): {os.path.basename(filepath)}")
        return None

    parsed = parse_filename(filepath)
    if parsed is None:
        print(f"  SKIP (unrecognised filename): {os.path.basename(filepath)}")
        return None
    scenario, sanitized_model, mode = parsed

    # Prefer model_name field from data over sanitized filename token
    model_name = data[0].get("model_name", sanitized_model)

    stats = defaultdict(lambda: {p: {"correct": 0, "total": 0} for p in PREFIXES})

    for entry in data:
        split = entry.get("split_name", "unknown")
        for p in PREFIXES:
            acc = entry.get(f"{p}_llm_acc", 0)
            stats[split][p]["correct"] += acc
            stats[split][p]["total"] += 1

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

    overall = {}
    for p in PREFIXES:
        total = sum(stats[s][p]["total"] for s in stats)
        correct = sum(stats[s][p]["correct"] for s in stats)
        overall[p] = round(correct / total, 4) if total else 0

    return {
        "filename": os.path.basename(filepath),
        "model_name": model_name,
        "scenario": scenario,
        "mode": mode,
        "total_entries": len(data),
        "overall": overall,
        "split_accuracies": split_accs,
    }


def print_table(all_results):
    prefix_labels = {"final_base": "f_base", "final_subques": "f_subq", "final_chat": "f_chat"}
    col_model = 42
    col_scen = 18
    p_w = 10

    print("\n" + "=" * 110)
    print("IN-CONTEXT ACCURACY SUMMARY (per model × scenario)")
    print("Overall accuracies across all splits")
    print("=" * 110)

    hdr = f"{'Model':<{col_model}}{'Scenario':<{col_scen}}{'Mode':<12}"
    for p in PREFIXES:
        hdr += f"  {prefix_labels[p]:>{p_w}}"
    print(hdr)
    print("-" * 110)

    for r in all_results:
        row = f"{r['model_name']:<{col_model}}{r['scenario']:<{col_scen}}{r['mode']:<12}"
        for p in PREFIXES:
            row += f"  {r['overall'][p]:>{p_w}.4f}"
        print(row)

    for split in SPLITS:
        print(f"\n--- {split} ---")
        hdr2 = f"{'Model':<{col_model}}{'Scenario':<{col_scen}}{'Mode':<12}"
        for p in PREFIXES:
            hdr2 += f"  {prefix_labels[p]:>{p_w}}"
        print(hdr2)
        print("-" * 100)
        for r in all_results:
            row = f"{r['model_name']:<{col_model}}{r['scenario']:<{col_scen}}{r['mode']:<12}"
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
            "scenario": r["scenario"],
            "mode": r["mode"],
            "total_entries": r["total_entries"],
        }
        for p in PREFIXES:
            row[f"overall_{p}_acc"] = r["overall"][p]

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
    parser = argparse.ArgumentParser(
        description="Accuracy summary for in_context_files_final results"
    )
    parser.add_argument(
        "--directory", default=DEFAULT_DIR,
        help=f"Directory with incontext_*_evaluated.json files (default: {DEFAULT_DIR})",
    )
    parser.add_argument(
        "--output_csv", default=None,
        help="Output CSV path (default: <directory>/incontext_accuracy_summary.csv)",
    )
    parser.add_argument(
        "--output_json", default=None,
        help="Output JSON path (default: <directory>/incontext_accuracy_summary.json)",
    )
    args = parser.parse_args()

    if not os.path.isdir(args.directory):
        print(f"Error: not a directory: {args.directory}")
        return

    json_files = sorted(
        glob.glob(os.path.join(args.directory, "incontext_*_evaluated.json"))
    )
    if not json_files:
        print(f"No incontext_*_evaluated.json files found in {args.directory}")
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

    all_results.sort(key=lambda r: (r["model_name"], r["scenario"], r["mode"]))
    print_table(all_results)

    csv_path = args.output_csv or os.path.join(
        args.directory, "incontext_accuracy_summary.csv"
    )
    json_path = args.output_json or os.path.join(
        args.directory, "incontext_accuracy_summary.json"
    )

    save_csv(all_results, csv_path)

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2, ensure_ascii=False)
    print(f"JSON saved to: {json_path}")

    print(f"\nDone. {len(all_results)} (model × scenario) combination(s) summarised.")


if __name__ == "__main__":
    main()
