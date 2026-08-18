#!/usr/bin/env python
"""Push the locally-built OOD eval dataset to the HuggingFace Hub (PUBLIC) + card.

Pushes the already-built & verified dataset (load_from_disk) so it publishes
EXACTLY what was inspected. Critically, it lets `push_to_hub` generate the
`dataset_info` + `configs` YAML (which powers the **dataset viewer**), then only
*enriches* the card body/metadata WITHOUT clobbering that YAML.

    HF_TOKEN=hf_xxx python push_ood_dataset.py \
        --hub_id yobro4619/vlm_ood_eval
"""
import argparse
import os
from collections import Counter

from datasets import load_from_disk
from huggingface_hub import DatasetCard, HfApi

CARD_BODY = """\
# VLM OOD Eval (textual-prior reliance study)

A **200-sample, open-ended, out-of-distribution** evaluation set for measuring
whether RL (GRPO) post-training of a vision-language model reduces **textual-prior
reliance** (answering from text patterns instead of the image). It is a *diverse OOD
probe drawn from several fields*, deliberately built from sources that do **not**
overlap (image-wise) with any dataset used to construct this project's training data.

## Composition (200 samples)

160 evenly drawn from 6 category sources + 40 from the ViLP textual-prior probe:

| category | source | HF id | n |
|---|---|---|---|
| OCR | OCR-VQA | `howard-hou/OCR-VQA` | 27 |
| chart_graphic_understanding | CharXiv | `princeton-nlp/CharXiv` | 27 |
| common_sense_and_physics | WHOOPS! | `nlphuji/whoops` | 27 |
| spatial_and_scene_reasoning | Q-Spatial-Bench | `andrewliao11/Q-Spatial-Bench` | 27 |
| visual_math_reasoning | MathVerse | `AI4Math/MathVerse` | 26 |
| visual_reasoning | VisualPuzzles | `neulab/VisualPuzzles` | 26 |
| vilp (probe) | ViLP | `ViLP/ViLP` | 40 |

All multiple-choice items were converted to **open-ended** form (no answer choices in
the question; `ground_truth` is the answer text as a string). For ViLP only the
**vision-required** variants are kept (the image whose answer differs from the text prior).

## Schema

| field | type | notes |
|---|---|---|
| `id` | string | `ood_NNNN` |
| `image` | image | RGB |
| `question` | string | open-ended (no choices) |
| `ground_truth` | string | answer text from the source dataset |
| `source` | string | originating benchmark (table above) |
| `category` | string | one of the 6 splits + `vilp` |

## Licensing & attribution

A research evaluation aggregate. **Each sample retains the license of its source
dataset** — consult the linked HF pages above and cite the original benchmarks.

## Intended use

Held-out OOD evaluation only (not training). Per-`category` accuracy enables a
base-vs-GRPO comparison; the `vilp` slice gives a direct textual-prior-reliance signal.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default=os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "data", "vlm_ood_eval"))
    ap.add_argument("--hub_id", default="yobro4619/vlm_ood_eval")
    ap.add_argument("--hf_token", default=os.environ.get("HF_TOKEN"))
    args = ap.parse_args()

    assert args.hf_token, "no token (pass --hf_token or set HF_TOKEN)"
    api = HfApi(token=args.hf_token)
    print("Authenticated as:", api.whoami().get("name"))

    ds = load_from_disk(args.path)
    print(f"Loaded {len(ds)} rows; by category: {dict(Counter(ds['category']))}")

    # 1. push data PUBLIC — regenerates README with dataset_info + configs (viewer!)
    print(f"Pushing dataset (public) → {args.hub_id}")
    ds.push_to_hub(args.hub_id, token=args.hf_token, private=False)

    # 2. ensure repo visibility is public (push_to_hub won't flip an existing repo)
    try:
        api.update_repo_visibility(args.hub_id, private=False, repo_type="dataset")
        print("Repo visibility: public")
    except Exception as e:
        print("visibility update note:", type(e).__name__, str(e)[:100])

    # 3. enrich the card body + tags WITHOUT clobbering the auto dataset_info/configs
    card = DatasetCard.load(args.hub_id, token=args.hf_token, repo_type="dataset")
    card.data["license"] = "other"
    card.data["task_categories"] = ["visual-question-answering"]
    card.data["language"] = ["en"]
    card.data["size_categories"] = ["n<1K"]
    card.data["tags"] = ["vlm", "vision-language-model", "out-of-distribution",
                         "textual-prior", "evaluation"]
    card.text = CARD_BODY
    card.push_to_hub(args.hub_id, token=args.hf_token, repo_type="dataset")
    print("Card updated (dataset_info/configs preserved → viewer enabled)")

    print(f"\nDone → https://huggingface.co/datasets/{args.hub_id}")


if __name__ == "__main__":
    main()
