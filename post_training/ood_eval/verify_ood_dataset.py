#!/usr/bin/env python
"""Verify the built OOD eval dataset (round-trip from disk).

Checks: total count, per-category/source counts, no empty question/ground_truth,
every image is RGB, and no multiple-choice residue leaked into questions.
Prints 2 example rows per category for eyeballing.
"""
import argparse
import os
import re
from collections import Counter

from datasets import load_from_disk

EXPECT_CATS = {
    "OCR", "chart_graphic_understanding", "common_sense_and_physics",
    "spatial_and_scene_reasoning", "visual_math_reasoning",
    "visual_reasoning", "vilp",
}
# residue patterns that would indicate an MCQ question slipped through
MCQ_PAT = re.compile(r"(Choices:|^\s*[A-E]\s*[:.]\s)", re.MULTILINE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "data", "vlm_ood_eval"))
    args = ap.parse_args()

    ds = load_from_disk(args.path)
    print(f"Loaded {len(ds)} rows from {args.path}\n")

    print("by category:", dict(Counter(ds["category"])))
    print("by source:  ", dict(Counter(ds["source"])), "\n")

    problems = []
    mcq_hits = 0
    non_rgb = 0
    empties = 0
    for r in ds:
        if not (r["question"] or "").strip():
            empties += 1
        if not (r["ground_truth"] or "").strip():
            empties += 1
        if r["image"].mode != "RGB":
            non_rgb += 1
        if MCQ_PAT.search(r["question"] or ""):
            mcq_hits += 1

    cats = set(ds["category"])
    print(f"distinct categories: {sorted(cats)}")
    if cats - EXPECT_CATS:
        problems.append(f"unexpected categories: {cats - EXPECT_CATS}")
    print(f"empty question/gt fields : {empties}")
    print(f"non-RGB images           : {non_rgb}")
    print(f"MCQ residue in questions : {mcq_hits}")
    if empties:
        problems.append(f"{empties} empty fields")
    if non_rgb:
        problems.append(f"{non_rgb} non-RGB images")
    if mcq_hits:
        problems.append(f"{mcq_hits} questions with MCQ residue")

    # 2 examples per category
    shown = Counter()
    print("\n--- examples (2/category) ---")
    for r in ds:
        c = r["category"]
        if shown[c] < 2:
            shown[c] += 1
            print(f"\n[{c} / {r['source']}] {r['id']}  (img {r['image'].size} {r['image'].mode})")
            print(f"  Q: {r['question'][:200]}")
            print(f"  A: {r['ground_truth'][:140]}")

    print("\n" + ("=" * 50))
    if problems:
        print("VERIFY: PROBLEMS FOUND:")
        for p in problems:
            print("  -", p)
    else:
        print("VERIFY: ALL CHECKS PASSED ✓")


if __name__ == "__main__":
    main()
