#!/usr/bin/env python
"""Evaluation script for InternVL3.5-8B (OpenGVLab/InternVL3_5-8B)."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torchvision.transforms as T
from PIL import Image
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer
from tqdm import tqdm
from common import (
    get_cli_args, load_dataset_samples, get_prompt,
    get_output_filepath, load_existing_results, save_results,
    build_sample_result, extract_answer, print_accuracy_summary,
    QUESTION_TYPES,
)

MODEL_NAME = "OpenGVLab/InternVL3_5-8B"
IS_VISION_MODEL = True

# ──────────────────────────────────────────────
# Image preprocessing (InternVL-specific)
# ──────────────────────────────────────────────

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transform(input_size):
    """Build the image transform pipeline for InternVL."""
    transform = T.Compose([
        T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return transform


def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
    """Find the closest aspect ratio from a set of target ratios."""
    best_ratio_diff = float('inf')
    best_ratio = (1, 1)
    area = width * height
    for ratio in target_ratios:
        target_aspect_ratio = ratio[0] / ratio[1]
        ratio_diff = abs(aspect_ratio - target_aspect_ratio)
        if ratio_diff < best_ratio_diff:
            best_ratio_diff = ratio_diff
            best_ratio = ratio
        elif ratio_diff == best_ratio_diff:
            if area > 0.5 * image_size * image_size * ratio[0] * ratio[1]:
                best_ratio = ratio
    return best_ratio


def dynamic_preprocess(image, min_num=1, max_num=12, image_size=448, use_thumbnail=False):
    """Dynamically split image into tiles based on aspect ratio."""
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    # Calculate the existing image aspect ratio
    target_ratios = set(
        (i, j) for n in range(min_num, max_num + 1)
        for i in range(1, n + 1) for j in range(1, n + 1)
        if i * j <= max_num and i * j >= min_num
    )
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

    # Find the closest aspect ratio to the target
    target_aspect_ratio = find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size
    )

    # Calculate the target width and height
    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    # Resize the image
    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size,
        )
        split_img = resized_img.crop(box)
        processed_images.append(split_img)
    assert len(processed_images) == blocks
    if use_thumbnail and len(processed_images) != 1:
        thumbnail_img = image.resize((image_size, image_size))
        processed_images.append(thumbnail_img)
    return processed_images


def preprocess_image_for_internvl(image, input_size=448, max_num=12):
    """Preprocess a PIL Image into a stacked pixel-values tensor for InternVL."""
    transform = build_transform(input_size=input_size)
    images = dynamic_preprocess(image, image_size=input_size, use_thumbnail=True, max_num=max_num)
    pixel_values = [transform(img) for img in images]
    pixel_values = torch.stack(pixel_values)
    return pixel_values


# ──────────────────────────────────────────────
# Model loading
# ──────────────────────────────────────────────

def load_model():
    """Load InternVL3.5-8B model and tokenizer."""
    print(f"Loading model: {MODEL_NAME} ...")
    model = AutoModel.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        use_flash_attn=False,
        trust_remote_code=True,
        device_map="auto",
    ).eval().cuda()

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME, trust_remote_code=True, use_fast=False
    )
    print("Model loaded successfully.")
    return model, tokenizer


# ──────────────────────────────────────────────
# Inference
# ──────────────────────────────────────────────

def run_inference(model, tokenizer, image, question, use_image=True):
    """Run inference for a single question (optionally with an image).

    Args:
        model:     The InternVL model.
        tokenizer: The corresponding tokenizer.
        image:     PIL Image or None.
        question:  The question string.
        use_image: Whether to use the image for this inference call.

    Returns:
        Cleaned answer string, or an error string on failure.
    """
    prompt_text = get_prompt(question, use_image)
    generation_config = dict(max_new_tokens=2048, do_sample=True, temperature=0.7)

    try:
        if use_image and image is not None:
            pixel_values = preprocess_image_for_internvl(image, input_size=448, max_num=12)
            pixel_values = pixel_values.to(torch.bfloat16).cuda()
            formatted_question = f"<image>\n{prompt_text}"
        else:
            pixel_values = None
            formatted_question = prompt_text

        with torch.no_grad():
            response = model.chat(tokenizer, pixel_values, formatted_question, generation_config)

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

    model, tokenizer = load_model()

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
                model, tokenizer, image, question, use_image=effective_use_image
            )

        result = build_sample_result(sample, responses, MODEL_NAME, mode)
        results.append(result)
        processed.add(sample["image_name"])
        save_results(results, output_path)

    print_accuracy_summary(results)
    print(f"Results saved to {output_path}")


if __name__ == "__main__":
    main()
