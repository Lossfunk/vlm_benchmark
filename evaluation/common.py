"""
Shared utilities for the VLM/LLM evaluation suite.

Provides dataset loading, VQA prompt, iterative JSON saving,
CLI argument parsing, and result construction — used by all
model-specific evaluation scripts.
"""

import os
import re
import json
import base64
import argparse
import tempfile
from io import BytesIO
from collections import defaultdict

from datasets import load_dataset
from PIL import Image

# ──────────────────────────────────────────────
# Constants
# ──────────────────────────────────────────────

DATASET_NAME = "yobro4619/final_common_image_dataset"
DATASET_SPLIT = "train"

QUESTION_TYPES = [
    {"question_col": "base_question",          "gt_col": "base_answer",          "prefix": "base"},
    {"question_col": "final_question_base",    "gt_col": "ground_truth_base",    "prefix": "final_base"},
    {"question_col": "final_question_subques", "gt_col": "ground_truth_subques", "prefix": "final_subques"},
    {"question_col": "final_question_chat",    "gt_col": "ground_truth_chat",    "prefix": "final_chat"},
    {"question_col": "final_question_direct",  "gt_col": "ground_truth_direct",  "prefix": "final_direct"},
]

DEFAULT_OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────

def get_cli_args(description: str, add_model_flag: bool = False) -> argparse.Namespace:
    """Standard CLI argument parser shared by all evaluation scripts.

    Always provides:
        --no_image      Run text-only inference (default: False)
        --max_samples   Limit number of samples processed (default: all)
        --output_dir    Directory for output JSON files

    When *add_model_flag* is True (OpenRouter script):
        --model         OpenRouter model identifier (required)
        --api_key       OpenRouter API key (falls back to OPENROUTER_API_KEY env var)
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--no_image", action="store_true",
        help="Run text-only inference without images (default: use images)",
    )
    parser.add_argument(
        "--max_samples", type=int, default=None,
        help="Max number of samples to process (default: all)",
    )
    parser.add_argument(
        "--output_dir", type=str, default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for output JSON files (default: {DEFAULT_OUTPUT_DIR})",
    )

    if add_model_flag:
        parser.add_argument(
            "--model", type=str, required=True,
            help="OpenRouter model identifier (e.g. openai/gpt-5-mini)",
        )
        parser.add_argument(
            "--api_key", type=str, default=None,
            help="OpenRouter API key (or set OPENROUTER_API_KEY env var)",
        )

    return parser.parse_args()


# ──────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────

def load_dataset_samples(max_samples: int = None) -> list:
    """Load the HuggingFace dataset and return as a list of dicts.

    Each dict contains all dataset columns including the PIL Image
    under the ``image`` key.  If *max_samples* is set, only that many
    samples are returned.
    """
    print(f"Loading dataset: {DATASET_NAME} ...")
    ds = load_dataset(DATASET_NAME, split=DATASET_SPLIT)
    samples = [dict(row) for row in ds]
    if max_samples is not None:
        samples = samples[:max_samples]
    print(f"Loaded {len(samples)} samples.")
    return samples


# ──────────────────────────────────────────────
# VQA Prompts
# ──────────────────────────────────────────────

def create_vqa_prompt(question: str) -> str:
    """Prompt for vision+text inference — instructs the model to use the image."""
    return (
        "You are an advanced Visual Question Answering (VQA) system with deep expertise in analyzing images.\n"
        "Your task is to carefully examine the given image and answer the question as accurately, clearly, and\n"
        "concisely as possible.\n"
        "\n"
        "1. **Uncertainty Handling**: If the image does not contain enough information to answer confidently,\n"
        "   state that clearly instead of making unsupported guesses.\n"
        "2. **Answer Format**: Provide the most direct and precise answer possible. Use complete sentences if\n"
        "   explanation is needed, otherwise give a short factual answer. Round off numerical answers to two decimal places.\n"
        "3. Do Not generate any additional text beyond the answer or any reasoning.\n"
        "\n"
        f"Question: {question}\n"
        "\n"
        "Output:"
    )


def create_text_only_prompt(question: str) -> str:
    """Prompt for text-only inference (--no_image) — no mention of images.

    The model should answer purely from its own parametric knowledge and
    general reasoning ability, without any visual context.
    """
    return (
        "You are an advanced Question Answering (QA) system with broad knowledge across many domains.\n"
        "Your task is to answer the following question as accurately, clearly, and concisely as possible\n"
        "based entirely on your own knowledge and reasoning.\n"
        "\n"
        "1. **Uncertainty Handling**: If you are not confident in the answer, state that clearly instead\n"
        "   of making unsupported guesses.\n"
        "2. **Answer Format**: Provide the most direct and precise answer possible. Use complete sentences if\n"
        "   explanation is needed, otherwise give a short factual answer. Round off numerical answers to two decimal places.\n"
        "3. Do Not generate any additional text beyond the answer or any reasoning.\n"
        "\n"
        f"Question: {question}\n"
        "\n"
        "Output:"
    )


def get_prompt(question: str, use_image: bool) -> str:
    """Select the appropriate prompt based on whether an image is available."""
    return create_vqa_prompt(question) if use_image else create_text_only_prompt(question)


# ──────────────────────────────────────────────
# Answer extraction
# ──────────────────────────────────────────────

def extract_answer(response_text: str) -> str:
    """Clean raw model output — split on 'Output:' if present, collapse whitespace."""
    if "Output:" in response_text:
        answer = response_text.split("Output:")[-1].strip()
    else:
        answer = response_text.strip()
    answer = re.sub(r"\s+", " ", answer).strip()
    return answer


# ──────────────────────────────────────────────
# File paths & persistence
# ──────────────────────────────────────────────

def _sanitize_model_name(model_name: str) -> str:
    """Replace characters that are invalid in filenames."""
    return model_name.replace("/", "_").replace("\\", "_").replace(":", "_").replace(" ", "_")


def get_output_filepath(output_dir: str, model_name: str, no_image: bool) -> str:
    """Return the output JSON path and ensure the directory exists.

    Pattern: ``{output_dir}/eval_{sanitized_model}_{with_image|no_image}.json``
    """
    os.makedirs(output_dir, exist_ok=True)
    suffix = "no_image" if no_image else "with_image"
    filename = f"eval_{_sanitize_model_name(model_name)}_{suffix}.json"
    return os.path.join(output_dir, filename)


def load_existing_results(filepath: str) -> tuple:
    """Load previously saved results for resume support.

    Returns:
        (results_list, set_of_processed_image_names)
    """
    if os.path.exists(filepath):
        try:
            with open(filepath, "r") as f:
                results = json.load(f)
            processed = {r["image_name"] for r in results}
            print(f"Resuming: loaded {len(results)} existing results from {filepath}")
            return results, processed
        except Exception as e:
            print(f"Warning: could not load existing results ({e}), starting fresh.")
    return [], set()


def save_results(results: list, filepath: str) -> None:
    """Atomically save the results list to JSON (write-to-tmp then rename)."""
    dir_name = os.path.dirname(filepath)
    fd, tmp_path = tempfile.mkstemp(dir=dir_name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(results, f, indent=2)
        os.replace(tmp_path, filepath)
    except Exception:
        # Clean up temp file on failure
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


# ──────────────────────────────────────────────
# Result construction
# ──────────────────────────────────────────────

def build_sample_result(
    sample: dict,
    responses: dict,
    model_name: str,
    mode: str,
) -> dict:
    """Build a standardised output dict for one sample.

    Args:
        sample:     A dict from the HF dataset (has ``id``, ``image_name``,
                    ``split_name``, and all question/gt columns).
        responses:  Mapping ``{prefix: model_response_string}`` — one entry
                    per element of ``QUESTION_TYPES``.
        model_name: Full model identifier string.
        mode:       ``"with_image"`` or ``"no_image"``.
    """
    result = {
        "id": sample["id"],
        "image_name": sample["image_name"],
        "split_name": sample["split_name"],
        "model_name": model_name,
        "mode": mode,
    }
    for qt in QUESTION_TYPES:
        prefix = qt["prefix"]
        result[f"{prefix}_question"] = str(sample.get(qt["question_col"], ""))
        result[f"{prefix}_ground_truth"] = str(sample.get(qt["gt_col"], ""))
        result[f"{prefix}_model_response"] = responses.get(prefix, "")
    return result


# ──────────────────────────────────────────────
# Image encoding (for API scripts)
# ──────────────────────────────────────────────

def image_to_base64_url(image: Image.Image, max_size: int = 1024) -> str:
    """Convert a PIL Image to a ``data:image/jpeg;base64,...`` URL.

    Resizes if either dimension exceeds *max_size* and converts RGBA to RGB.
    """
    if image.mode == "RGBA":
        bg = Image.new("RGB", image.size, (255, 255, 255))
        bg.paste(image, mask=image.split()[3] if len(image.split()) > 3 else None)
        image = bg
    elif image.mode != "RGB":
        image = image.convert("RGB")

    w, h = image.size
    if w > max_size or h > max_size:
        scale = max_size / max(w, h)
        image = image.resize((int(w * scale), int(h * scale)), Image.LANCZOS)

    buf = BytesIO()
    image.save(buf, format="JPEG", quality=85)
    b64 = base64.b64encode(buf.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}"


# ──────────────────────────────────────────────
# Accuracy summary
# ──────────────────────────────────────────────

def evaluate_exact_match(model_answer: str, ground_truth: str) -> int:
    """Case-insensitive exact-match evaluation."""
    return 1 if model_answer.lower().strip() == str(ground_truth).lower().strip() else 0


def print_accuracy_summary(results: list) -> None:
    """Print a per-split-name, per-question-type accuracy table to stdout."""
    if not results:
        print("No results to summarise.")
        return

    # Gather stats
    stats = defaultdict(lambda: {qt["prefix"]: {"correct": 0, "total": 0} for qt in QUESTION_TYPES})

    for r in results:
        split = r["split_name"]
        for qt in QUESTION_TYPES:
            p = qt["prefix"]
            resp = r.get(f"{p}_model_response", "")
            gt = r.get(f"{p}_ground_truth", "")
            if resp and not resp.startswith("ERROR"):
                stats[split][p]["total"] += 1
                stats[split][p]["correct"] += evaluate_exact_match(resp, gt)

    # Header
    prefixes = [qt["prefix"] for qt in QUESTION_TYPES]
    col_w = 14
    header = f"{'Split':<35}" + "".join(f"{p:<{col_w}}" for p in prefixes) + f"{'Samples':<10}"
    print("\n" + "=" * len(header))
    print(f"ACCURACY SUMMARY  (mode: {results[0].get('mode', '?')})")
    print("=" * len(header))
    print(header)
    print("-" * len(header))

    overall = {p: {"correct": 0, "total": 0} for p in prefixes}
    for split in sorted(stats.keys()):
        row = f"{split:<35}"
        for p in prefixes:
            c, t = stats[split][p]["correct"], stats[split][p]["total"]
            acc = c / t if t > 0 else 0.0
            row += f"{acc:<{col_w}.4f}"
            overall[p]["correct"] += c
            overall[p]["total"] += t
        row += f"{stats[split][prefixes[0]]['total']:<10}"
        print(row)

    print("-" * len(header))
    row = f"{'OVERALL':<35}"
    for p in prefixes:
        c, t = overall[p]["correct"], overall[p]["total"]
        acc = c / t if t > 0 else 0.0
        row += f"{acc:<{col_w}.4f}"
    row += f"{overall[prefixes[0]]['total']:<10}"
    print(row)
    print("=" * len(header) + "\n")
