#!/usr/bin/env python
"""Concurrent OpenRouter API in-context evaluation script.

Uses asyncio + aiohttp to run up to 128 API calls concurrently, dramatically
speeding up evaluation compared to the sequential eval_openrouter.py.

Usage:
    python eval_openrouter_concurrent.py --model "qwen/qwen3.5-397b-a17b" --api_key $OPENROUTER_API_KEY
    python eval_openrouter_concurrent.py --model "qwen/qwen3.5-397b-a17b" --max_samples 5
    python eval_openrouter_concurrent.py --model "qwen/qwen3.5-397b-a17b" --concurrency 64
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import re
import asyncio
import aiohttp
from common_incontext import (
    get_cli_args, load_dataset_samples, extract_answer as _extract_answer,
    image_to_base64_url, select_scenarios, build_incontext_block,
    create_incontext_prompt, load_existing_results, save_results,
    build_incontext_sample_result, print_accuracy_summary,
    QUESTION_TYPES,
)

OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"


def extract_answer(response_text: str) -> str:
    """Strip <think>...</think> reasoning blocks before extracting the answer.

    Qwen3 reasoning models wrap chain-of-thought in <think> tags. We strip
    those first, then delegate to the shared extractor.
    """
    text = re.sub(r"<think>.*?</think>", "", response_text, flags=re.DOTALL).strip()
    return _extract_answer(text)


DEFAULT_CONCURRENCY = 16


async def run_openrouter_inference_async(
    session: aiohttp.ClientSession,
    semaphore: asyncio.Semaphore,
    api_key: str,
    model_name: str,
    image_data_url: str | None,
    prompt_text: str,
    use_image: bool = True,
    max_retries: int = 3,
) -> str:
    """Run a single inference call via OpenRouter, respecting the semaphore."""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    if use_image and image_data_url is not None:
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_text},
                    {"type": "image_url", "image_url": {"url": image_data_url}},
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

    current_max_tokens = 16384

    async with semaphore:
        for attempt in range(max_retries):
            payload = {
                "model": model_name,
                "messages": messages,
                "max_tokens": current_max_tokens,
                "temperature": 0.7,
            }

            try:
                async with session.post(
                    OPENROUTER_API_URL,
                    headers=headers,
                    json=payload,
                    timeout=aiohttp.ClientTimeout(total=600),
                ) as response:
                    status = response.status

                    if status == 429:
                        wait_time = 10 * (attempt + 1)
                        print(f"  Rate limited (429), waiting {wait_time}s...")
                        await asyncio.sleep(wait_time)
                        continue

                    if status == 503:
                        wait_time = 5 * (attempt + 1)
                        print(f"  Service unavailable (503), waiting {wait_time}s...")
                        await asyncio.sleep(wait_time)
                        continue

                    if status != 200:
                        try:
                            resp_json = await response.json()
                            error_msg = resp_json.get("error", {}).get(
                                "message", await response.text()
                            )
                        except Exception:
                            error_msg = await response.text()
                        print(f"  API error {status}: {error_msg}")
                        if attempt < max_retries - 1:
                            await asyncio.sleep(3 * (attempt + 1))
                            continue
                        return f"ERROR {status}: {error_msg}"

                    resp_json = await response.json()
                    choice = resp_json["choices"][0]
                    finish_reason = choice.get("finish_reason")
                    native_finish_reason = choice.get("native_finish_reason", "")
                    msg = choice["message"]
                    model_response = msg.get("content")

                    # Reasoning models sometimes put the answer only in `reasoning`
                    # with content=None — fall back to that field if needed
                    if model_response is None:
                        model_response = msg.get("reasoning")

                    if model_response is not None:
                        return extract_answer(model_response)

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
                        return f"ERROR: content_filter (native={native_finish_reason})"

                    if attempt < max_retries - 1:
                        print(f"  Retrying in {3 * (attempt + 1)}s...")
                        await asyncio.sleep(3 * (attempt + 1))
                        continue

                    return f"ERROR: null content (finish_reason={reason_detail})"

            except asyncio.TimeoutError:
                print(f"  Timeout on attempt {attempt + 1}")
                if attempt < max_retries - 1:
                    await asyncio.sleep(3)
                    continue
                return f"ERROR: Request timeout after {max_retries} attempts"

            except Exception as e:
                print(f"  Unexpected error: {type(e).__name__}: {e}")
                return f"ERROR {type(e).__name__}: {e}"

    return f"ERROR: Max retries ({max_retries}) exceeded"


async def process_sample(
    session: aiohttp.ClientSession,
    semaphore: asyncio.Semaphore,
    api_key: str,
    model_name: str,
    sample: dict,
    scenario: dict,
    effective_use_image: bool,
    mode: str,
) -> dict | None:
    """Process a single sample: build prompts for all 3 question types, run them concurrently."""
    incontext = build_incontext_block(sample, scenario)
    if not incontext:
        return None

    # Pre-encode image once (CPU work, but small)
    image_data_url = None
    if effective_use_image and sample.get("image") is not None:
        image_data_url = image_to_base64_url(sample["image"])

    # Launch all 3 question-type inferences concurrently
    async def infer_question(qt):
        prompt_text = create_incontext_prompt(
            sample[qt["question_col"]], incontext, effective_use_image
        )
        result = await run_openrouter_inference_async(
            session, semaphore, api_key, model_name,
            image_data_url, prompt_text, use_image=effective_use_image,
        )
        return qt["prefix"], result

    tasks = [infer_question(qt) for qt in QUESTION_TYPES]
    results = await asyncio.gather(*tasks)
    responses = dict(results)

    return build_incontext_sample_result(
        sample, scenario["name"], incontext, responses, model_name, mode
    )


async def run_scenario(
    api_key: str,
    model_name: str,
    scenario: dict,
    samples: list,
    args,
    effective_use_image: bool,
    mode: str,
    concurrency: int,
):
    """Run one scenario with concurrent API calls."""
    from common_incontext import get_output_filepath

    output_path = get_output_filepath(
        args.output_dir, model_name, scenario["name"], args.no_image
    )
    results, processed = load_existing_results(output_path)

    pending = [s for s in samples if s.get("image_name") not in processed]
    print(
        f"\n[{scenario['name']}] {len(processed)} done, "
        f"{len(pending)} pending  ->  {output_path}"
    )

    if not pending:
        print_accuracy_summary(results, scenario=scenario["name"])
        return

    semaphore = asyncio.Semaphore(concurrency)
    connector = aiohttp.TCPConnector(limit=concurrency, limit_per_host=concurrency)

    async with aiohttp.ClientSession(connector=connector) as session:
        # Process in batches for incremental saving
        batch_size = concurrency
        for batch_start in range(0, len(pending), batch_size):
            batch = pending[batch_start : batch_start + batch_size]

            tasks = [
                process_sample(
                    session, semaphore, api_key, model_name,
                    sample, scenario, effective_use_image, mode,
                )
                for sample in batch
            ]

            batch_results = await asyncio.gather(*tasks)

            for sample, result in zip(batch, batch_results):
                if result is not None:
                    results.append(result)
                    processed.add(sample.get("image_name"))

            save_results(results, output_path)
            done = len(processed)
            total = done + len(pending) - (batch_start + len(batch))
            print(
                f"  [{scenario['name']}] Saved batch — "
                f"{done} done, {max(0, len(pending) - batch_start - len(batch))} remaining"
            )

    print_accuracy_summary(results, scenario=scenario["name"])
    print(f"[{scenario['name']}] Results saved to {output_path}")


def main():
    import argparse

    # Extend CLI args with concurrency flag
    args = get_cli_args(
        "Concurrent OpenRouter in-context VLM/LLM evaluation",
        add_model_flag=True,
    )

    api_key = args.api_key or os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        print("Error: API key required via --api_key or OPENROUTER_API_KEY env var")
        sys.exit(1)

    model_name = args.model
    effective_use_image = not args.no_image
    mode = "with_image" if effective_use_image else "no_image"

    # Parse concurrency from env or default
    concurrency = int(os.getenv("CONCURRENCY", str(DEFAULT_CONCURRENCY)))

    samples = load_dataset_samples(args.max_samples)
    scenarios = select_scenarios(args.scenarios)

    print(f"Model: {model_name}  |  Mode: {mode}  |  Concurrency: {concurrency}")
    print(f"Scenarios: {[s['name'] for s in scenarios]}")

    for scenario in scenarios:
        asyncio.run(
            run_scenario(
                api_key, model_name, scenario, samples, args,
                effective_use_image, mode, concurrency,
            )
        )


if __name__ == "__main__":
    main()
