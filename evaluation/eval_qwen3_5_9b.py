#!/usr/bin/env python
"""Evaluation script for Qwen/Qwen3.5-9B (Vision-Language Model).

Requires transformers>=5.3.0 (for the qwen3_5 architecture):
    python eval_qwen3_5_9b.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from tqdm import tqdm
from common import (
    get_cli_args, load_dataset_samples, get_prompt,
    get_output_filepath, load_existing_results, save_results,
    build_sample_result, extract_answer, print_accuracy_summary,
    QUESTION_TYPES,
)

MODEL_NAME = "Qwen/Qwen3.5-9B"
IS_VISION_MODEL = True


def load_model():
    """Load the Qwen3.5-9B VLM and processor."""
    from transformers import Qwen3_5ForConditionalGeneration, AutoProcessor

    print(f"Loading model: {MODEL_NAME} ...")
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        MODEL_NAME,
        torch_dtype="auto",
        device_map="auto",
    )
    model.eval()

    min_pixels = 256 * 28 * 28
    max_pixels = 1280 * 28 * 28
    processor = AutoProcessor.from_pretrained(
        MODEL_NAME,
        min_pixels=min_pixels,
        max_pixels=max_pixels,
    )
    print("Model loaded successfully.")
    return model, processor


def run_inference(model, processor, image, question, use_image=True):
    """Run a single VQA inference and return the extracted answer string."""
    from qwen_vl_utils import process_vision_info

    prompt_text = get_prompt(question, use_image)

    try:
        if use_image and image is not None:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": prompt_text},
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

        text = processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        inputs = inputs.to(model.device)

        with torch.no_grad():
            generated_ids = model.generate(
                **inputs, max_new_tokens=2048, do_sample=True, temperature=0.7
            )
            generated_ids_trimmed = [
                out_ids[len(in_ids):]
                for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            output_text = processor.batch_decode(
                generated_ids_trimmed,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=False,
            )

        return extract_answer(output_text[0])

    except Exception as e:
        print(f"  Inference error: {e}")
        return f"ERROR: {e}"


def main():
    args = get_cli_args(f"Evaluation: {MODEL_NAME}")
    samples = load_dataset_samples(args.max_samples)
    output_path = get_output_filepath(args.output_dir, MODEL_NAME, args.no_image)
    results, processed = load_existing_results(output_path)

    model, processor = load_model()

    effective_use_image = IS_VISION_MODEL and (not args.no_image)
    mode = "with_image" if effective_use_image else "no_image"
    print(f"Mode: {mode} | Model: {MODEL_NAME}")

    for sample in tqdm(samples, desc=f"Evaluating {MODEL_NAME}"):
        if sample["image_name"] in processed:
            continue

        image = sample["image"] if effective_use_image else None
        responses = {}
        for qt in QUESTION_TYPES:
            question = sample[qt["question_col"]]
            responses[qt["prefix"]] = run_inference(
                model, processor, image, question, use_image=effective_use_image,
            )

        result = build_sample_result(sample, responses, MODEL_NAME, mode)
        results.append(result)
        processed.add(sample["image_name"])
        save_results(results, output_path)

    print_accuracy_summary(results)
    print(f"Results saved to {output_path}")


if __name__ == "__main__":
    main()
