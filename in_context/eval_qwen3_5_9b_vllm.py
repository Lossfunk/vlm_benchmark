#!/usr/bin/env python
"""vLLM-backed in-context evaluation for Qwen/Qwen3.5-9B.

This script hits a *locally-hosted* vLLM OpenAI-compatible server and fires
requests concurrently via an async HTTP client. vLLM batches in-flight
requests on the GPU, so this is typically 10-20× faster than the synchronous
HuggingFace loop in ``eval_qwen3_5_9b.py``.

It resumes from existing result files automatically: any sample whose
``image_name`` already appears in the scenario's output JSON is skipped.

================================================================
Step 1 — Start the vLLM server (in a separate terminal, same box)
================================================================

    vllm serve Qwen/Qwen3.5-9B \\
        --port 8000 \\
        --dtype bfloat16 \\
        --max-model-len 8192 \\
        --gpu-memory-utilization 0.90 \\
        --limit-mm-per-prompt image=1 \\
        --trust-remote-code

Wait until you see ``Uvicorn running on http://0.0.0.0:8000``.

================================================================
Step 2 — Run this script
================================================================

    # All 3 scenarios, 24 concurrent requests (recommended starting point)
    python eval_qwen3_5_9b_vllm.py --concurrency 24

    # Only the scenario that has pending samples
    python eval_qwen3_5_9b_vllm.py --scenarios new_subquestions --concurrency 24

    # Quick smoke test
    python eval_qwen3_5_9b_vllm.py --max_samples 4 --concurrency 4
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
import asyncio
import httpx
from tqdm.asyncio import tqdm_asyncio

from common_incontext import (
    load_dataset_samples, extract_answer, image_to_base64_url,
    QUESTION_TYPES, select_scenarios, build_incontext_block,
    create_incontext_prompt, build_incontext_sample_result,
    get_output_filepath, load_existing_results, save_results,
    DEFAULT_OUTPUT_DIR,
)

MODEL_NAME = "Qwen/Qwen3.5-9B"
IS_VISION_MODEL = True

DEFAULT_VLLM_URL = "http://localhost:8000/v1/chat/completions"


# ──────────────────────────────────────────────
# Single request
# ──────────────────────────────────────────────

async def call_vllm(
    client: httpx.AsyncClient,
    url: str,
    api_key: str,
    model: str,
    image_b64_url,
    prompt_text: str,
    max_tokens: int,
    max_retries: int = 3,
) -> str:
    """Fire a single chat-completions request at the vLLM server."""
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if image_b64_url:
        content = [
            {"type": "text", "text": prompt_text},
            {"type": "image_url", "image_url": {"url": image_b64_url}},
        ]
    else:
        content = [{"type": "text", "text": prompt_text}]

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": 0.7,
    }

    for attempt in range(max_retries):
        try:
            resp = await client.post(url, headers=headers, json=payload)
            if resp.status_code != 200:
                if attempt < max_retries - 1:
                    await asyncio.sleep(2 * (attempt + 1))
                    continue
                return f"ERROR {resp.status_code}: {resp.text[:200]}"

            data = resp.json()
            choice = data["choices"][0]
            text = choice["message"]["content"]
            if text is None:
                finish = choice.get("finish_reason", "unknown")
                return f"ERROR: null content (finish_reason={finish})"
            return extract_answer(text)

        except Exception as e:
            if attempt < max_retries - 1:
                await asyncio.sleep(2 * (attempt + 1))
                continue
            return f"ERROR: {type(e).__name__}: {e}"

    return "ERROR: max retries exceeded"


# ──────────────────────────────────────────────
# Per-sample driver (fires all 3 question-types in parallel)
# ──────────────────────────────────────────────

async def process_sample(
    client, url, api_key, model, sample, incontext, use_image,
    semaphore, max_tokens,
):
    image_b64 = image_to_base64_url(sample["image"]) if use_image else None

    async def one(qt):
        async with semaphore:
            prompt = create_incontext_prompt(
                sample[qt["question_col"]], incontext, use_image
            )
            answer = await call_vllm(
                client, url, api_key, model, image_b64, prompt, max_tokens
            )
            return qt["prefix"], answer

    pairs = await asyncio.gather(*(one(qt) for qt in QUESTION_TYPES))
    return dict(pairs)


# ──────────────────────────────────────────────
# Scenario driver
# ──────────────────────────────────────────────

async def run_scenario(args, samples, scenario, model_name):
    output_path = get_output_filepath(
        args.output_dir, model_name, scenario["name"], args.no_image
    )
    results, processed = load_existing_results(output_path)

    use_image = IS_VISION_MODEL and (not args.no_image)
    mode = "with_image" if use_image else "no_image"

    # Build pending list (skip resumed, skip samples with empty in-context)
    pending = []
    skipped_empty = 0
    for s in samples:
        if s.get("image_name") in processed:
            continue
        incontext = build_incontext_block(s, scenario)
        if not incontext:
            skipped_empty += 1
            continue
        pending.append((s, incontext))

    print(
        f"\n[{scenario['name']}] {len(processed)} done, {len(pending)} pending, "
        f"{skipped_empty} skipped (empty context)  →  {output_path}"
    )
    if not pending:
        return

    semaphore = asyncio.Semaphore(args.concurrency)
    save_lock = asyncio.Lock()

    # Chunk samples so saves are incremental but concurrency stays high.
    # Each sample issues 3 requests, so chunk ~= concurrency / 3 * K.
    chunk_size = max(1, args.chunk_size)

    timeout = httpx.Timeout(args.request_timeout)
    limits = httpx.Limits(
        max_connections=args.concurrency * 2,
        max_keepalive_connections=args.concurrency * 2,
    )

    async with httpx.AsyncClient(timeout=timeout, limits=limits) as client:
        pbar_desc = f"{model_name} | {scenario['name']}"

        async def handle(sample, incontext):
            try:
                responses = await process_sample(
                    client, args.vllm_url, args.api_key, model_name,
                    sample, incontext, use_image,
                    semaphore, args.max_tokens,
                )
            except Exception as e:
                responses = {
                    qt["prefix"]: f"ERROR: {type(e).__name__}: {e}"
                    for qt in QUESTION_TYPES
                }

            result = build_incontext_sample_result(
                sample, scenario["name"], incontext, responses,
                model_name, mode,
            )
            async with save_lock:
                results.append(result)
                save_results(results, output_path)

        for i in range(0, len(pending), chunk_size):
            chunk = pending[i : i + chunk_size]
            await tqdm_asyncio.gather(
                *(handle(s, ic) for s, ic in chunk),
                desc=f"{pbar_desc} [{i + 1}-{i + len(chunk)}/{len(pending)}]",
                leave=False,
            )

    print(f"[{scenario['name']}] Done. Saved to {output_path}")


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────

def get_args():
    parser = argparse.ArgumentParser(
        description=f"vLLM-backed in-context evaluation for {MODEL_NAME}",
    )
    parser.add_argument(
        "--model", default=MODEL_NAME,
        help=f"Model identifier (must match the one vLLM is serving; default: {MODEL_NAME})",
    )
    parser.add_argument(
        "--vllm_url", default=DEFAULT_VLLM_URL,
        help=f"vLLM OpenAI chat-completions endpoint (default: {DEFAULT_VLLM_URL})",
    )
    parser.add_argument(
        "--api_key", default=os.getenv("VLLM_API_KEY", "EMPTY"),
        help="vLLM server token (default: 'EMPTY' — vLLM accepts any value by default)",
    )
    parser.add_argument(
        "--concurrency", type=int, default=24,
        help="Max in-flight requests to vLLM (default: 24). "
             "Raise until GPU is saturated, lower if you hit OOM on the server.",
    )
    parser.add_argument(
        "--chunk_size", type=int, default=32,
        help="Number of samples per save-checkpoint chunk (default: 32). "
             "Each sample issues 3 requests.",
    )
    parser.add_argument(
        "--max_tokens", type=int, default=2048,
        help="Max generation tokens per response (default: 2048)",
    )
    parser.add_argument(
        "--request_timeout", type=float, default=300.0,
        help="Per-request timeout in seconds (default: 300)",
    )
    parser.add_argument(
        "--max_samples", type=int, default=None,
        help="Process only the first N samples (default: all)",
    )
    parser.add_argument(
        "--output_dir", default=DEFAULT_OUTPUT_DIR,
        help=f"Output directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--no_image", action="store_true",
        help="Text-only inference (no image attached).",
    )
    parser.add_argument(
        "--scenarios", default=None,
        help="Comma-separated scenarios to run, e.g. 'new_subquestions' "
             "or 'base,subquestions'. Default: all three.",
    )
    return parser.parse_args()


async def health_check(url, api_key):
    """Ping the /models endpoint to confirm vLLM is reachable."""
    models_url = url.rsplit("/chat/completions", 1)[0] + "/models"
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            r = await client.get(
                models_url, headers={"Authorization": f"Bearer {api_key}"}
            )
            if r.status_code == 200:
                served = [m.get("id") for m in r.json().get("data", [])]
                print(f"vLLM server OK — serving: {served}")
                return served
            print(f"vLLM /models returned {r.status_code}: {r.text[:200]}")
    except Exception as e:
        print(f"vLLM health check failed: {e}")
        print(f"Is the server running at {url}?")
    return None


def main():
    args = get_args()
    samples = load_dataset_samples(args.max_samples)
    scenarios = select_scenarios(args.scenarios)

    print(f"Model:        {args.model}")
    print(f"vLLM URL:     {args.vllm_url}")
    print(f"Concurrency:  {args.concurrency}")
    print(f"Chunk size:   {args.chunk_size}")
    print(f"Max tokens:   {args.max_tokens}")
    print(f"Scenarios:    {[s['name'] for s in scenarios]}")
    print(f"Samples:      {len(samples)}")
    print(f"Output dir:   {args.output_dir}")
    print()

    async def run_all():
        served = await health_check(args.vllm_url, args.api_key)
        if served and args.model not in served:
            print(
                f"Warning: requested model {args.model!r} is not in the "
                f"server's served list {served}. Requests may fail."
            )
        for scenario in scenarios:
            await run_scenario(args, samples, scenario, args.model)

    asyncio.run(run_all())
    print("\nAll requested scenarios complete.")


if __name__ == "__main__":
    main()
