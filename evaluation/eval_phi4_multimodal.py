#!/usr/bin/env python
"""Evaluation script for Phi-4-multimodal-instruct (microsoft/Phi-4-multimodal-instruct)."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from transformers import AutoModelForCausalLM, AutoProcessor
from tqdm import tqdm
from common import (
    get_cli_args, load_dataset_samples, get_prompt,
    get_output_filepath, load_existing_results, save_results,
    build_sample_result, extract_answer, print_accuracy_summary,
    QUESTION_TYPES,
)

MODEL_NAME = "microsoft/Phi-4-multimodal-instruct"
IS_VISION_MODEL = True


# ──────────────────────────────────────────────
# Model loading
# ──────────────────────────────────────────────

def load_model():
    """Load Phi-4-multimodal-instruct model and processor."""
    print(f"Loading model: {MODEL_NAME} ...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        device_map="cuda",
        trust_remote_code=True,
        torch_dtype="auto",
        _attn_implementation='eager',
    )

    # num_crops=16 for single-frame (best quality)
    processor = AutoProcessor.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        num_crops=16,
    )
    print("Model loaded successfully.")
    return model, processor


# ──────────────────────────────────────────────
# Inference
# ──────────────────────────────────────────────

def run_inference(model, processor, image, question, use_image=True):
    """Run inference for a single question (optionally with an image).

    Args:
        model:     The Phi-4 model.
        processor: The corresponding processor.
        image:     PIL Image or None.
        question:  The question string.
        use_image: Whether to use the image for this inference call.

    Returns:
        Cleaned answer string, or an error string on failure.
    """
    prompt_text = get_prompt(question, use_image)

    try:
        if use_image and image is not None:
            # Prepend image placeholder for single-image input
            content = f"<|image_1|>\n{prompt_text}"
            messages = [{"role": "user", "content": content}]

            prompt = processor.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

            inputs = processor(prompt, [image], return_tensors="pt").to("cuda")
        else:
            # Text-only: no image placeholder
            messages = [{"role": "user", "content": prompt_text}]

            prompt = processor.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )

            inputs = processor(prompt, return_tensors="pt").to("cuda")

        with torch.no_grad():
            generate_ids = model.generate(
                **inputs,
                eos_token_id=processor.tokenizer.eos_token_id,
                max_new_tokens=2048,
                temperature=0.7,
                do_sample=True,
                num_logits_to_keep=1,
            )

        # Strip input tokens from generated output
        generate_ids = generate_ids[:, inputs['input_ids'].shape[1]:]
        response = processor.batch_decode(
            generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]

        return extract_answer(response)

    except Exception as e:
        print(f"  Inference error: {e}")
        return f"ERROR: {e}"


# ──────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────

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
                model, processor, image, question, use_image=effective_use_image
            )

        result = build_sample_result(sample, responses, MODEL_NAME, mode)
        results.append(result)
        processed.add(sample["image_name"])
        save_results(results, output_path)

    print_accuracy_summary(results)
    print(f"Results saved to {output_path}")


if __name__ == "__main__":
    main()
