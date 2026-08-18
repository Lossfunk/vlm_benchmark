"""
Question Similarity Analysis — base_question vs final_question_direct
Uses Claude Sonnet 4.5 via OpenRouter API.

Compares the semantic similarity between base_question and final_question_direct
for each sample in yobro4619/final_common_image_dataset.

Usage:
    python direct_similarity_analysis.py --api_key YOUR_KEY
    python direct_similarity_analysis.py --api_key YOUR_KEY --max_samples 10

Output:
    results/direct_similarity_results.json
    Each entry:
        {
            "id": "1",
            "split_name": "OCR",
            "base_question": "...",
            "final_question_direct": "...",
            "similarity_score": 1-5,
            "similarity_response": "raw model output"
        }
"""

import os
import sys
import re
import json
import time
import base64
import argparse
import requests
from io import BytesIO
from PIL import Image
from datasets import load_dataset
from tqdm import tqdm

OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
MODEL_NAME = "anthropic/claude-sonnet-4-5"
OUTPUT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "direct_similarity_results.json")


def image_to_base64_url(image, max_size=1024):
    """Convert PIL image to base64 data URL (JPEG)."""
    if image.mode == "RGBA":
        bg = Image.new("RGB", image.size, (255, 255, 255))
        bg.paste(image, mask=image.split()[3])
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


def create_similarity_prompt(question1, question2):
    """Prompt asking Claude to rate semantic similarity 1-5."""
    return f"""You are an expert at analyzing the semantic similarity between questions in the context of visual question answering tasks.

Your task is to rate the similarity between two questions that are both related to the provided image. The similarity should reflect how closely the questions align in their intent, meaning, and the information they seek to extract from the image.

SIMILARITY RATING SCALE (1-5):
1 - Not Similar: The questions ask about entirely different aspects of the image with minimal or no overlap in meaning or intent. They may reference the same image but focus on completely different elements, concepts, or information.

2 - Slightly Similar: The questions have some thematic overlap or reference related aspects of the image, but diverge significantly in their core intent, focus, or the specific information they seek.

3 - Moderately Similar: The questions share noticeable similarities in intent and focus, addressing related aspects of the image. However, they differ in scope, specificity, or approach to the information being requested.

4 - Very Similar: The questions are closely aligned in meaning and purpose, asking for essentially the same information with only minor differences in phrasing, emphasis, or level of detail.

5 - Nearly Identical: The questions are semantically equivalent, asking for the same information in the same way. Any differences in wording are negligible and do not affect the core meaning or intent.

EVALUATION CRITERIA:
- Consider the SEMANTIC MEANING, not just word overlap
- Focus on what information each question is trying to extract from the image
- Consider the context of the visual elements being referenced
- Evaluate whether answering one question would essentially answer the other
- Look at the scope, specificity, and intent of each question

IMPORTANT INSTRUCTIONS:
- Output ONLY a single number from 1 to 5
- Do NOT provide any explanation, reasoning, or additional text
- Base your rating on the questions in relation to the provided image

Question 1: {question1}

Question 2: {question2}"""


def parse_score(text):
    """Extract integer 1-5 from model response."""
    match = re.search(r"\b([1-5])\b", text.strip())
    if match:
        return int(match.group())
    print(f"  Warning: could not parse score from: {text!r}")
    return None


def run_similarity_inference(api_key, image, question1, question2, max_retries=3):
    """Call OpenRouter API with image + prompt, return (score, raw_response)."""
    prompt_text = create_similarity_prompt(question1, question2)
    data_url = image_to_base64_url(image)

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt_text},
                {"type": "image_url", "image_url": {"url": data_url}},
            ],
        }
    ]
    payload = {
        "model": MODEL_NAME,
        "messages": messages,
        "max_tokens": 16,
        "temperature": 0.1,
    }

    for attempt in range(max_retries):
        try:
            response = requests.post(OPENROUTER_API_URL, headers=headers, json=payload, timeout=90)

            if response.status_code == 429:
                wait = 10 * (attempt + 1)
                print(f"  429 rate limit, waiting {wait}s...")
                time.sleep(wait)
                continue

            if response.status_code == 503:
                wait = 5 * (attempt + 1)
                print(f"  503 unavailable, waiting {wait}s...")
                time.sleep(wait)
                continue

            if response.status_code != 200:
                try:
                    err = response.json().get("error", {}).get("message", response.text[:200])
                except Exception:
                    err = response.text[:200]
                print(f"  API error {response.status_code}: {err}")
                if attempt < max_retries - 1:
                    time.sleep(3 * (attempt + 1))
                    continue
                return None, f"[Error {response.status_code}: {err}]"

            resp_json = response.json()
            choice = resp_json["choices"][0]
            content = choice["message"]["content"]

            if content is None:
                finish = choice.get("finish_reason", "unknown")
                native = choice.get("native_finish_reason", "")
                if finish == "content_filter" or "filter" in str(native).lower():
                    return None, f"[Error: content_filter]"
                if attempt < max_retries - 1:
                    time.sleep(3 * (attempt + 1))
                    continue
                return None, f"[null content, finish_reason={finish}]"

            score = parse_score(content)
            return score, content.strip()

        except requests.exceptions.Timeout:
            print(f"  Timeout on attempt {attempt + 1}")
            if attempt < max_retries - 1:
                time.sleep(3)
                continue
            return None, "[Error: timeout]"

        except Exception as e:
            print(f"  Unexpected error: {e}")
            return None, f"[Error: {e}]"

    return None, f"[Error: max retries exceeded]"


def load_existing_results(output_file):
    if os.path.exists(output_file):
        try:
            with open(output_file, "r") as f:
                results = json.load(f)
            print(f"Loaded {len(results)} existing results, resuming...")
            return results
        except Exception as e:
            print(f"Could not load existing results ({e}), starting fresh")
    return []


def save_results(results, output_file):
    tmp = output_file + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    os.replace(tmp, output_file)


def main():
    parser = argparse.ArgumentParser(
        description="Similarity analysis: base_question vs final_question_direct via OpenRouter"
    )
    parser.add_argument("--api_key", type=str, default=None,
                        help="OpenRouter API key (or set OPENROUTER_API_KEY env var)")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Limit number of new samples to process (default: all)")
    parser.add_argument("--output_file", type=str, default=OUTPUT_FILE,
                        help=f"Output JSON path (default: {OUTPUT_FILE})")
    args = parser.parse_args()

    api_key = args.api_key or os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        print("Error: provide --api_key or set OPENROUTER_API_KEY")
        sys.exit(1)

    os.makedirs(os.path.dirname(args.output_file), exist_ok=True)

    results = load_existing_results(args.output_file)
    processed_ids = {r["id"] for r in results}

    print("Loading dataset: yobro4619/final_common_image_dataset...")
    dataset = load_dataset("yobro4619/final_common_image_dataset", split="train")
    print(f"Dataset loaded: {len(dataset)} samples")

    pending = [s for s in dataset if str(s["id"]) not in processed_ids]
    if args.max_samples is not None:
        pending = pending[: args.max_samples]

    print(f"Samples to process: {len(pending)}")
    print(f"Model: {MODEL_NAME} via OpenRouter")
    print(f"Output: {args.output_file}")
    print("=" * 80)

    for sample in tqdm(pending, desc="Assessing similarity"):
        sample_id = str(sample["id"])
        try:
            base_q = sample["base_question"]
            direct_q = sample["final_question_direct"]
            image = sample["image"]

            score, response_text = run_similarity_inference(
                api_key, image, base_q, direct_q
            )
            time.sleep(0.5)  # rate limiting

            results.append({
                "id": sample_id,
                "split_name": sample.get("split_name", ""),
                "base_question": base_q,
                "final_question_direct": direct_q,
                "similarity_score": score,
                "similarity_response": response_text,
            })

            save_results(results, args.output_file)

        except Exception as e:
            print(f"Error on sample {sample_id}: {e}")
            continue

    print("=" * 80)
    valid = [r for r in results if r.get("similarity_score") is not None]
    scores = [r["similarity_score"] for r in valid]
    mean = sum(scores) / len(scores) if scores else 0
    print(f"Done. {len(results)} total | {len(valid)} valid | mean score = {mean:.4f}")
    print(f"Results saved to: {args.output_file}")


if __name__ == "__main__":
    main()
