#!/usr/bin/env python
"""Build a unified, open-ended OOD eval dataset (200 samples) for the GRPO study.

200 rows = 160 from 6 clean per-category sources (even split, ~27 each) + 40 from
the ViLP textual-prior probe. Every source is provenance-checked to NOT reuse
images from the 21 datasets the parent project consumed (see
post_training/tasks/todo.md / memory `ood_eval_dataset_selection`).

Everything is normalized to ONE open-ended schema (NO multiple choice):
    id (str) · image (RGB) · question (str) · ground_truth (str) · source · category

Run (CPU/network only — login node OK):
    python build_ood_dataset.py \
        --hf_token $HF_TOKEN
    # then, after local verification:
    ... --push_to_hub --hub_id yobro4619/vlm_ood_eval

Extraction recipes were each verified on real rows (2026-05-22).
"""

import argparse
import itertools
import json
import os
import random
import re

from datasets import Dataset, Features, Image, Value, load_dataset

# ----------------------------------------------------------------------------
# category label per source (matches the parent pipeline's split_name strings)
CAT_OCR = "OCR"
CAT_CHART = "chart_graphic_understanding"
CAT_CS = "common_sense_and_physics"
CAT_SPATIAL = "spatial_and_scene_reasoning"
CAT_MATH = "visual_math_reasoning"
CAT_VR = "visual_reasoning"
CAT_VILP = "vilp"

# even split of 160 across the 6 category sources (4×27 + 2×26 = 160)
PER_SOURCE_DEFAULT = {
    "OCR-VQA": 27,
    "CharXiv": 27,
    "WHOOPS": 27,
    "Q-Spatial-Bench": 27,
    "MathVerse": 26,
    "VisualPuzzles": 26,
}
VILP_DEFAULT = 40

_LETTER_IDX = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4, "F": 5}


def _to_rgb(img):
    """Return a PIL image in RGB mode, or None if not a usable image."""
    if img is None:
        return None
    try:
        if img.mode != "RGB":
            img = img.convert("RGB")
        return img
    except Exception:
        return None


def _rec(img, question, answer, source, category):
    """Build one normalized record, or None if any required field is empty."""
    img = _to_rgb(img)
    q = (question or "").strip()
    a = ("" if answer is None else str(answer)).strip()
    if img is None or not q or not a:
        return None
    return {"image": img, "question": q, "ground_truth": a,
            "source": source, "category": category}


# ----------------------------------------------------------------------------
# per-source pools: each returns a list of normalized records (the candidate pool)

def pool_ocrvqa(token, rng, pool_size=400):
    ds = load_dataset("howard-hou/OCR-VQA", split="test",
                      streaming=True, token=token)
    out = []
    for row in itertools.islice(ds, pool_size):
        qs, ans = row.get("questions") or [], row.get("answers") or []
        if not qs or not ans:
            continue
        k = rng.randrange(min(len(qs), len(ans)))  # diversify question type
        r = _rec(row.get("image"), qs[k], ans[k], "OCR-VQA", CAT_OCR)
        if r:
            out.append(r)
    return out


def pool_charxiv(token, rng):
    ds = load_dataset("princeton-nlp/CharXiv", split="validation", token=token)
    out = []
    for row in ds:
        r = _rec(row.get("image"), row.get("reasoning_q"),
                 row.get("reasoning_a"), "CharXiv", CAT_CHART)
        if r:
            out.append(r)
    return out


def pool_whoops(token, rng):
    ds = load_dataset("nlphuji/whoops", split="test",
                      revision="refs/convert/parquet", token=token)
    out = []
    for row in ds:
        raw = row.get("question_answering_pairs")
        try:
            pairs = json.loads(raw) if isinstance(raw, str) else raw
        except Exception:
            continue
        pairs = [p for p in (pairs or []) if p and len(p) == 2 and p[0] and p[1]]
        if not pairs:
            continue
        q, a = pairs[rng.randrange(len(pairs))]  # one QA per image
        r = _rec(row.get("image"), q, a, "WHOOPS", CAT_CS)
        if r:
            out.append(r)
    return out


def pool_qspatial(token, rng):
    ds = load_dataset("andrewliao11/Q-Spatial-Bench", split="QSpatial_plus",
                      token=token)
    out = []
    for row in ds:
        val, unit = row.get("answer_value"), row.get("answer_unit")
        if val is None or not unit:
            continue
        gt = f"{val} {unit}"
        r = _rec(row.get("image"), row.get("question"), gt,
                 "Q-Spatial-Bench", CAT_SPATIAL)
        if r:
            out.append(r)
    return out


def pool_mathverse(token, rng):
    ds = load_dataset("AI4Math/MathVerse", "testmini", split="testmini",
                      token=token)
    out = []
    for row in ds:
        if row.get("problem_version") != "Text Dominant":  # dedup the 5 versions
            continue
        qfe = row.get("question_for_eval") or ""
        letter = str(row.get("answer") or "").strip().upper()
        if "Choices:" not in qfe or not letter:
            continue
        stem_raw, choices_raw = qfe.split("Choices:", 1)
        stem = re.sub(r"\s*\(\s*\)\s*$", "", stem_raw.strip()).strip()
        choice = {}
        for line in choices_raw.strip().split("\n"):
            m = re.match(r"^([A-Z]):(.+)$", line.strip())
            if m:
                choice[m.group(1)] = m.group(2).strip()
        if letter not in choice:
            continue
        r = _rec(row.get("image"), stem, choice[letter], "MathVerse", CAT_MATH)
        if r:
            out.append(r)
    return out


def pool_visualpuzzles(token, rng):
    ds = load_dataset("neulab/VisualPuzzles", split="train", token=token)
    out = []
    for row in ds:
        opts = row.get("options")
        if not opts:  # None / empty => visual-panel choices, not open-ended
            continue
        idx = _LETTER_IDX.get(str(row.get("answer") or "").strip().upper(), -1)
        if idx < 0 or idx >= len(opts):
            continue
        r = _rec(row.get("image"), row.get("question"), opts[idx],
                 "VisualPuzzles", CAT_VR)
        if r:
            out.append(r)
    return out


def pool_vilp(token, rng):
    """Vision-required samples only: one (image2/answer2 or image3/answer3) per Q."""
    ds = load_dataset("ViLP/ViLP", split="train", token=token)
    out = []
    for row in ds:
        prior = str(row.get("answer1") or "").strip()
        cands = []
        for img_k, ans_k in (("image2", "answer2"), ("image3", "answer3")):
            ans = str(row.get(ans_k) or "").strip()
            if row.get(img_k) is not None and ans and ans != prior:
                cands.append((img_k, ans))
        if not cands:
            continue
        img_k, ans = cands[rng.randrange(len(cands))]
        r = _rec(row.get(img_k), row.get("question"), ans, "ViLP", CAT_VILP)
        if r:
            out.append(r)
    return out


POOLS = {
    "OCR-VQA": pool_ocrvqa,
    "CharXiv": pool_charxiv,
    "WHOOPS": pool_whoops,
    "Q-Spatial-Bench": pool_qspatial,
    "MathVerse": pool_mathverse,
    "VisualPuzzles": pool_visualpuzzles,
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--vilp", type=int, default=VILP_DEFAULT)
    ap.add_argument("--out_dir", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "data", "vlm_ood_eval"))
    ap.add_argument("--push_to_hub", action="store_true")
    ap.add_argument("--hub_id", default="yobro4619/vlm_ood_eval")
    ap.add_argument("--hf_token", default=os.environ.get("HF_TOKEN"))
    args = ap.parse_args()

    rng = random.Random(args.seed)
    records = []

    for name, fn in POOLS.items():
        want = PER_SOURCE_DEFAULT[name]
        print(f"\n=== {name}: loading pool ...", flush=True)
        pool = fn(args.hf_token, rng)
        print(f"    pool={len(pool)} valid rows; sampling {want}")
        if len(pool) < want:
            print(f"    WARNING: pool ({len(pool)}) < target ({want}); taking all")
            picked = pool
        else:
            picked = rng.sample(pool, want)
        records.extend(picked)

    print(f"\n=== ViLP: loading pool ...", flush=True)
    vpool = pool_vilp(args.hf_token, rng)
    print(f"    pool={len(vpool)} vision-required rows; sampling {args.vilp}")
    records.extend(vpool if len(vpool) < args.vilp else rng.sample(vpool, args.vilp))

    # final shuffle + global ids
    rng.shuffle(records)
    for i, r in enumerate(records):
        r["id"] = f"ood_{i:04d}"

    features = Features({
        "id": Value("string"),
        "image": Image(),
        "question": Value("string"),
        "ground_truth": Value("string"),
        "source": Value("string"),
        "category": Value("string"),
    })
    ds = Dataset.from_list(records, features=features)

    # ---- manifest ----
    print("\n" + "=" * 60)
    print(f"BUILT {len(ds)} samples")
    from collections import Counter
    print("by source:  ", dict(Counter(ds["source"])))
    print("by category:", dict(Counter(ds["category"])))
    print("=" * 60)
    seen = set()
    for r in records:
        if r["category"] not in seen:
            seen.add(r["category"])
            print(f"\n[{r['category']} / {r['source']}]  {r['id']}")
            print(f"  Q: {r['question'][:160]}")
            print(f"  A: {r['ground_truth'][:120]}")

    os.makedirs(os.path.dirname(args.out_dir), exist_ok=True)
    ds.save_to_disk(args.out_dir)
    pq = args.out_dir.rstrip("/") + ".parquet"
    ds.to_parquet(pq)
    print(f"\nSaved → {args.out_dir}\n        {pq}")

    if args.push_to_hub:
        print(f"\nPushing → https://huggingface.co/datasets/{args.hub_id}")
        ds.push_to_hub(args.hub_id, token=args.hf_token, private=True)
        print("Pushed.")
    else:
        print("\n(local only — re-run with --push_to_hub --hub_id ... to publish)")


if __name__ == "__main__":
    main()
