#!/usr/bin/env python
"""Unified OpenRouter API evaluation script for VLM/LLM models.

Supports both vision and text-only models via the --model flag.
Uses the shared common.py module for dataset loading, prompt construction,
result building, and persistence.

Supported models (pass the full ID via --model):
    - qwen/qwen3.5-397b-a17b
    - InternVL3_5-78B
    - meta-llama/llama-3.3-70b-instruct  (text-only)
    - anthropic/claude-sonnet-4.6
    - google/gemini-3.1-flash-lite-preview
    - google/gemini-2.5-pro
    - openai/gpt-5-mini
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import time
import requests
from tqdm import tqdm
from common import (
    get_cli_args, load_dataset_samples, get_prompt,
    get_output_filepath, load_existing_results, save_results,
    build_sample_result, extract_answer, print_accuracy_summary,
    image_to_base64_url, QUESTION_TYPES,
)

# Models that are text-only and should never receive images
TEXT_ONLY_API_MODELS = {"meta-llama/llama-3.3-70b-instruct"}


def run_openrouter_inference(
    api_key: str,
    model_name: str,
    image,
    question: str,
    use_image: bool = True,
    max_retries: int = 3,
) -> str:
    """Run inference via the OpenRouter chat-completions API.

    Handles vision (multimodal) and text-only payloads, plus retry
    logic for rate limits, service errors, token-length issues, and
    content filters.
    """
    prompt_text = get_prompt(question, use_image)

    url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    # Build messages -- include image only when appropriate
    if use_image and image is not None:
        data_url = image_to_base64_url(image)
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_text},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ]
    else:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_text},
                ],
            }
        ]

    current_max_tokens = 2048

    for attempt in range(max_retries):
        payload = {
            "model": model_name,
            "messages": messages,
            "max_tokens": current_max_tokens,
            "temperature": 0.7,
        }

        try:
            response = requests.post(
                url, headers=headers, json=payload, timeout=90
            )

            # --- Rate limit ---
            if response.status_code == 429:
                wait_time = 10 * (attempt + 1)
                print(f"  Rate limited (429), waiting {wait_time}s...")
                time.sleep(wait_time)
                continue

            # --- Service unavailable ---
            if response.status_code == 503:
                wait_time = 5 * (attempt + 1)
                print(f"  Service unavailable (503), waiting {wait_time}s...")
                time.sleep(wait_time)
                continue

            # --- Other HTTP errors ---
            if response.status_code != 200:
                try:
                    error_msg = (
                        response.json()
                        .get("error", {})
                        .get("message", response.text)
                    )
                except Exception:
                    error_msg = response.text
                print(f"  API error {response.status_code}: {error_msg}")
                if attempt < max_retries - 1:
                    time.sleep(3 * (attempt + 1))
                    continue
                return f"ERROR {response.status_code}: {error_msg}"

            # --- Successful response ---
            resp_json = response.json()
            choice = resp_json["choices"][0]
            finish_reason = choice.get("finish_reason")
            native_finish_reason = choice.get("native_finish_reason", "")

            model_response = choice["message"]["content"]

            if model_response is not None:
                return extract_answer(model_response)

            # Content is null -- figure out why
            reason_detail = native_finish_reason or finish_reason or "unknown"
            print(
                f"  Null content -- finish_reason={finish_reason}, "
                f"native={native_finish_reason}"
            )

            if finish_reason == "length" or native_finish_reason == "length":
                current_max_tokens = current_max_tokens * 2
                print(
                    f"  Token limit hit, retrying with "
                    f"max_tokens={current_max_tokens}..."
                )
                continue

            if finish_reason == "content_filter" or "filter" in str(
                native_finish_reason
            ).lower():
                return (
                    f"ERROR: content_filter (native={native_finish_reason})"
                )

            # Generic null -- retry in case it's transient
            if attempt < max_retries - 1:
                print(f"  Retrying in {3 * (attempt + 1)}s...")
                time.sleep(3 * (attempt + 1))
                continue

            return f"ERROR: null content (finish_reason={reason_detail})"

        except requests.exceptions.Timeout:
            print(f"  Timeout on attempt {attempt + 1}")
            if attempt < max_retries - 1:
                time.sleep(3)
                continue
            return f"ERROR: Request timeout after {max_retries} attempts"

        except Exception as e:
            print(f"  Unexpected error: {type(e).__name__}: {e}")
            return f"ERROR {type(e).__name__}: {e}"

    return f"ERROR: Max retries ({max_retries}) exceeded"


def main():
    args = get_cli_args("OpenRouter VLM/LLM Evaluation", add_model_flag=True)

    api_key = args.api_key or os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        print(
            "Error: API key required via --api_key or "
            "OPENROUTER_API_KEY env var"
        )
        sys.exit(1)

    model_name = args.model
    is_text_only = model_name in TEXT_ONLY_API_MODELS
    effective_use_image = (not is_text_only) and (not args.no_image)
    mode = "with_image" if effective_use_image else "no_image"

    print(f"Model: {model_name}")
    print(f"Text-only API model: {is_text_only}")
    print(f"Mode: {mode}")

    samples = load_dataset_samples(args.max_samples)
    output_path = get_output_filepath(
        args.output_dir, model_name, args.no_image or is_text_only
    )
    results, processed = load_existing_results(output_path)

    for sample in tqdm(samples, desc=f"Evaluating {model_name}"):
        if sample["image_name"] in processed:
            continue

        image = sample["image"] if effective_use_image else None
        responses = {}
        for qt in QUESTION_TYPES:
            question = sample[qt["question_col"]]
            responses[qt["prefix"]] = run_openrouter_inference(
                api_key,
                model_name,
                image,
                question,
                use_image=effective_use_image,
            )
            time.sleep(0.5)  # rate limiting between questions

        result = build_sample_result(sample, responses, model_name, mode)
        results.append(result)
        processed.add(sample["image_name"])
        save_results(results, output_path)

    print_accuracy_summary(results)
    print(f"Results saved to {output_path}")


if __name__ == "__main__":
    main()
