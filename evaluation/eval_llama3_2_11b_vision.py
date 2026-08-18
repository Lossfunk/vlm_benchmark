#!/usr/bin/env python
"""Evaluation script for Llama 3.2 11B Vision Instruct."""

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

MODEL_NAME = "meta-llama/Llama-3.2-11B-Vision-Instruct"
IS_VISION_MODEL = True


def load_model():
    """Load the Llama 3.2 11B Vision model and processor."""
    from transformers import MllamaForConditionalGeneration, AutoProcessor

    print(f"Loading model: {MODEL_NAME} ...")
    model = MllamaForConditionalGeneration.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    processor = AutoProcessor.from_pretrained(MODEL_NAME)
    model.eval()
    print("Model loaded successfully.")
    return model, processor


def run_inference(model, processor, image, question, use_image=True):
    """Run a single VQA inference and return the extracted answer string."""
    prompt_text = get_prompt(question, use_image)

    try:
        if use_image and image is not None:
            conversation = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": prompt_text},
                    ],
                },
            ]
            prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
            inputs = processor(images=image, text=prompt, return_tensors="pt").to(model.device)
        else:
            conversation = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt_text},
                    ],
                },
            ]
            prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
            inputs = processor(text=prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            output = model.generate(**inputs, max_new_tokens=2048, do_sample=True, temperature=0.7)

        # Decode only the newly generated tokens (exclude the input prompt tokens)
        response_text = processor.decode(
            output[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True
        )
        return extract_answer(response_text)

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
