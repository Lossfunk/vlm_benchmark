"""
Shared utilities for the in-context learning evaluation suite.

Provides dataset loading, scenario definitions, in-context prompt construction,
context formatters, iterative JSON saving, CLI argument parsing, and result
construction — used by all model-specific in-context evaluation scripts.

Each experiment tests whether providing in-context Q&A pairs (about the SAME
image) helps VLMs answer hard image-dependent questions. Three scenarios:
    - base              : single base_question/base_answer pair
    - subquestions      : multiple Q&A pairs from the `subquestions` field
    - new_subquestions  : multiple Q&A pairs from the `new_subquestions` field

For each (sample × scenario), 3 test questions are answered:
    final_question_base, final_question_subques, final_question_chat
"""

import os
import re
import ast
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

# Only the 3 "final" question types are tested in the in-context experiments
QUESTION_TYPES = [
    {"question_col": "final_question_base",    "gt_col": "ground_truth_base",    "prefix": "final_base"},
    {"question_col": "final_question_subques", "gt_col": "ground_truth_subques", "prefix": "final_subques"},
    {"question_col": "final_question_chat",    "gt_col": "ground_truth_chat",    "prefix": "final_chat"},
]

# Three in-context scenarios — each script runs all three per sample
SCENARIOS = [
    {"name": "base",             "field": None,                "formatter": "base"},
    {"name": "subquestions",     "field": "subquestions",      "formatter": "list"},
    {"name": "new_subquestions", "field": "new_subquestions",  "formatter": "list"},
]

DEFAULT_OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────

def get_cli_args(description: str, add_model_flag: bool = False) -> argparse.Namespace:
    """Standard CLI argument parser shared by all in-context evaluation scripts.

    Always provides:
        --no_image      Run text-only inference (default: False)
        --max_samples   Limit number of samples processed (default: all)
        --output_dir    Directory for output JSON files
        --scenarios     Comma-separated scenario names to run (default: all)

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
    parser.add_argument(
        "--scenarios", type=str, default=None,
        help="Comma-separated scenarios to run, e.g. 'base,subquestions' "
             "(default: all three)",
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


def select_scenarios(args_scenarios: str):
    """Return the list of SCENARIO dicts to run, filtered by --scenarios if set."""
    if not args_scenarios:
        return SCENARIOS
    requested = {s.strip() for s in args_scenarios.split(",") if s.strip()}
    selected = [s for s in SCENARIOS if s["name"] in requested]
    unknown = requested - {s["name"] for s in SCENARIOS}
    if unknown:
        raise SystemExit(
            f"Unknown scenarios: {sorted(unknown)}. "
            f"Valid: {[s['name'] for s in SCENARIOS]}"
        )
    return selected


# ──────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────

def load_dataset_samples(max_samples: int = None) -> list:
    """Load the HuggingFace dataset and return as a list of dicts."""
    print(f"Loading dataset: {DATASET_NAME} ...")
    ds = load_dataset(DATASET_NAME, split=DATASET_SPLIT)
    samples = [dict(row) for row in ds]
    if max_samples is not None:
        samples = samples[:max_samples]
    print(f"Loaded {len(samples)} samples.")
    return samples


# ──────────────────────────────────────────────
# Context formatters (clean numbered Q/A list)
# ──────────────────────────────────────────────

def _coerce_qa_list(raw):
    """Coerce a raw field into list[{question, answer}].

    Handles native list, JSON-string, Python-literal-string representations,
    and the quirky ``str(numpy_array_of_dicts)`` format used by the HF dataset
    for the ``subquestions`` field (which uses ``\\n`` between dicts instead
    of commas and so cannot be parsed directly by ``ast.literal_eval``).
    """
    if raw is None:
        return []
    if isinstance(raw, list):
        return [
            x for x in raw
            if isinstance(x, dict) and "question" in x and "answer" in x
        ]
    if isinstance(raw, dict):
        # Some fields may be dict-of-lists keyed by index
        values = list(raw.values())
        if values and isinstance(values[0], dict):
            return _coerce_qa_list(values)
    if isinstance(raw, str):
        s = raw.strip()
        # Try direct parsers first
        for parser in (json.loads, ast.literal_eval):
            try:
                parsed = parser(s)
                return _coerce_qa_list(parsed)
            except Exception:
                continue
        # Fallback: parse each dict literal individually. The dataset's
        # ``subquestions`` field is serialised as ``str(numpy_array)`` which
        # uses ``\n`` (or any whitespace) between dicts rather than commas.
        items = []
        for match in re.finditer(r"\{[^{}]*\}", s, flags=re.DOTALL):
            try:
                item = ast.literal_eval(match.group())
                if isinstance(item, dict) and "question" in item and "answer" in item:
                    items.append(item)
            except Exception:
                continue
        return items
    return []


def format_base_context(sample: dict) -> str:
    """Format the single base Q/A pair as a numbered in-context block."""
    base_q = str(sample.get("base_question", "")).strip()
    base_a = str(sample.get("base_answer", "")).strip()
    if not base_q or not base_a:
        return ""
    return (
        "Below is a question-answer pair for the SAME image you are currently viewing. "
        "Use this context to better understand the image.\n"
        "\n"
        f"Q1: {base_q}\n"
        f"A1: {base_a}"
    )


def format_list_context(sample: dict, field: str) -> str:
    """Format a list-of-dicts field as a numbered Q1/A1/Q2/A2 block."""
    items = _coerce_qa_list(sample.get(field))
    if not items:
        return ""
    lines = [
        "Below are question-answer pairs for the SAME image you are currently viewing. "
        "Use this context to better understand the image.",
        "",
    ]
    for i, qa in enumerate(items, start=1):
        q = str(qa.get("question") or "").strip()
        a = str(qa.get("answer") or "").strip()
        if not q or not a:
            continue
        lines.append(f"Q{i}: {q}")
        lines.append(f"A{i}: {a}")
    if len(lines) <= 2:
        return ""
    return "\n".join(lines)


def build_incontext_block(sample: dict, scenario: dict) -> str:
    """Dispatch to the correct formatter for a given scenario."""
    if scenario["formatter"] == "base":
        return format_base_context(sample)
    if scenario["formatter"] == "list":
        return format_list_context(sample, scenario["field"])
    raise ValueError(f"Unknown scenario formatter: {scenario['formatter']}")


# ──────────────────────────────────────────────
# Prompt templates
# ──────────────────────────────────────────────

VQA_HEADER = (
    "You are an advanced Visual Question Answering (VQA) system with deep expertise in analyzing images.\n"
    "Your task is to carefully examine the given image and answer the question as accurately, clearly, and\n"
    "concisely as possible.\n"
    "\n"
    "1. **Uncertainty Handling**: If the image does not contain enough information to answer confidently,\n"
    "   state that clearly instead of making unsupported guesses.\n"
    "2. **Answer Format**: Provide the most direct and precise answer possible. Use complete sentences if\n"
    "   explanation is needed, otherwise give a short factual answer. Round off numerical answers to two decimal places.\n"
    "3. Do Not generate any additional text beyond the answer or any reasoning.\n"
)

TEXT_ONLY_HEADER = (
    "You are an advanced Question Answering (QA) system with broad knowledge across many domains.\n"
    "Your task is to answer the following question as accurately, clearly, and concisely as possible\n"
    "based entirely on your own knowledge and reasoning.\n"
    "\n"
    "1. **Uncertainty Handling**: If you are not confident in the answer, state that clearly instead\n"
    "   of making unsupported guesses.\n"
    "2. **Answer Format**: Provide the most direct and precise answer possible. Use complete sentences if\n"
    "   explanation is needed, otherwise give a short factual answer. Round off numerical answers to two decimal places.\n"
    "3. Do Not generate any additional text beyond the answer or any reasoning.\n"
)


def create_incontext_prompt(question: str, incontext_block: str, use_image: bool) -> str:
    """Build the full prompt: system header + in-context block + test question."""
    header = VQA_HEADER if use_image else TEXT_ONLY_HEADER
    closing = (
        "Now answer the following question about the same image:"
        if use_image
        else "Now answer the following question:"
    )
    return (
        f"{header}"
        "\n"
        f"{incontext_block}\n"
        "\n"
        f"{closing}\n"
        "\n"
        f"Question: {question}\n"
        "\n"
        "Output:"
    )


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
    return (
        model_name.replace("/", "_")
        .replace("\\", "_")
        .replace(":", "_")
        .replace(" ", "_")
    )


def get_output_filepath(
    output_dir: str,
    model_name: str,
    scenario: str,
    no_image: bool,
) -> str:
    """Return the output JSON path and ensure the directory exists.

    Pattern: ``{output_dir}/incontext_{scenario}_{sanitized_model}_{with_image|no_image}.json``
    """
    os.makedirs(output_dir, exist_ok=True)
    suffix = "no_image" if no_image else "with_image"
    filename = (
        f"incontext_{scenario}_{_sanitize_model_name(model_name)}_{suffix}.json"
    )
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
    dir_name = os.path.dirname(filepath) or "."
    fd, tmp_path = tempfile.mkstemp(dir=dir_name, suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        os.replace(tmp_path, filepath)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


# ──────────────────────────────────────────────
# Result construction
# ──────────────────────────────────────────────

def build_incontext_sample_result(
    sample: dict,
    scenario: str,
    incontext_content: str,
    responses: dict,
    model_name: str,
    mode: str,
) -> dict:
    """Build a standardised output dict for one (sample × scenario) entry.

    Args:
        sample:            A dict from the HF dataset.
        scenario:          The scenario name (``base`` / ``subquestions`` / ``new_subquestions``).
        incontext_content: The formatted in-context block injected into the prompt.
        responses:         Mapping ``{prefix: model_response_string}`` — one entry per QUESTION_TYPES.
        model_name:        Full model identifier string.
        mode:              ``"with_image"`` or ``"no_image"``.
    """
    result = {
        "id": sample.get("id"),
        "image_name": sample.get("image_name"),
        "split_name": sample.get("split_name"),
        "model_name": model_name,
        "mode": mode,
        "scenario": scenario,
        "incontext_content": incontext_content,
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
    """Convert a PIL Image to a ``data:image/jpeg;base64,...`` URL."""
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
# Accuracy summary (exact-match, for quick feedback during runs)
# ──────────────────────────────────────────────

def evaluate_exact_match(model_answer: str, ground_truth: str) -> int:
    """Case-insensitive exact-match evaluation."""
    return 1 if model_answer.lower().strip() == str(ground_truth).lower().strip() else 0


def print_accuracy_summary(results: list, scenario: str = None) -> None:
    """Print a per-split-name, per-question-type accuracy table to stdout."""
    if not results:
        print("No results to summarise.")
        return

    stats = defaultdict(
        lambda: {qt["prefix"]: {"correct": 0, "total": 0} for qt in QUESTION_TYPES}
    )

    for r in results:
        split = r.get("split_name", "?")
        for qt in QUESTION_TYPES:
            p = qt["prefix"]
            resp = r.get(f"{p}_model_response", "")
            gt = r.get(f"{p}_ground_truth", "")
            if resp and not str(resp).startswith("ERROR"):
                stats[split][p]["total"] += 1
                stats[split][p]["correct"] += evaluate_exact_match(resp, gt)

    prefixes = [qt["prefix"] for qt in QUESTION_TYPES]
    col_w = 14
    header = (
        f"{'Split':<35}"
        + "".join(f"{p:<{col_w}}" for p in prefixes)
        + f"{'Samples':<10}"
    )
    scen_label = f"  scenario: {scenario}" if scenario else ""
    print("\n" + "=" * len(header))
    print(f"ACCURACY SUMMARY  (mode: {results[0].get('mode', '?')}{scen_label})")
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


# ──────────────────────────────────────────────
# Main scenario loop (shared by every evaluator script)
# ──────────────────────────────────────────────

def run_incontext_eval(
    model_name: str,
    is_vision_model: bool,
    args,
    samples: list,
    inference_fn,
    progress_desc: str = None,
) -> None:
    """Drive the scenario × sample × question-type loop for any evaluator script.

    ``inference_fn(image, prompt_text, use_image)`` must be a closure that
    wraps the model/processor/api_key and returns the cleaned answer string.
    """
    from tqdm import tqdm

    effective_use_image = is_vision_model and (not args.no_image)
    mode = "with_image" if effective_use_image else "no_image"
    scenarios = select_scenarios(args.scenarios)

    print(f"Model: {model_name}  |  Mode: {mode}")
    print(f"Scenarios: {[s['name'] for s in scenarios]}")

    for scenario in scenarios:
        output_path = get_output_filepath(
            args.output_dir, model_name, scenario["name"], args.no_image
        )
        results, processed = load_existing_results(output_path)

        pending = [s for s in samples if s.get("image_name") not in processed]
        print(
            f"\n[{scenario['name']}] {len(processed)} done, "
            f"{len(pending)} pending  →  {output_path}"
        )

        desc = f"{progress_desc or model_name} | {scenario['name']}"
        for sample in tqdm(pending, desc=desc):
            incontext = build_incontext_block(sample, scenario)
            if not incontext:
                continue  # no valid context for this sample in this scenario

            image = sample["image"] if effective_use_image else None
            responses = {}
            for qt in QUESTION_TYPES:
                prompt_text = create_incontext_prompt(
                    sample[qt["question_col"]], incontext, effective_use_image
                )
                responses[qt["prefix"]] = inference_fn(
                    image=image,
                    prompt_text=prompt_text,
                    use_image=effective_use_image,
                )

            result = build_incontext_sample_result(
                sample, scenario["name"], incontext, responses, model_name, mode
            )
            results.append(result)
            processed.add(sample.get("image_name"))
            save_results(results, output_path)

        print_accuracy_summary(results, scenario=scenario["name"])
        print(f"[{scenario['name']}] Results saved to {output_path}")
