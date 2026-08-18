#!/usr/bin/env python
"""In-context evaluation script for InternVL3.5-8B (OpenGVLab/InternVL3_5-8B).

Runs all 3 in-context scenarios (base, subquestions, new_subquestions) in a
single invocation, loading the model once. For each (sample × scenario), the
model answers the 3 "final" questions using the in-context block as additional
context in the prompt.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torchvision.transforms as T
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoModel, AutoTokenizer
from common_incontext import (
    get_cli_args, load_dataset_samples, extract_answer,
    run_incontext_eval,
)

MODEL_NAME = "OpenGVLab/InternVL3_5-8B"
IS_VISION_MODEL = True

# ──────────────────────────────────────────────
# Image preprocessing (InternVL-specific dynamic tiling)
# ──────────────────────────────────────────────

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_transform(input_size):
    return T.Compose([
        T.Lambda(lambda img: img.convert('RGB') if img.mode != 'RGB' else img),
        T.Resize((input_size, input_size), interpolation=InterpolationMode.BICUBIC),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def find_closest_aspect_ratio(aspect_ratio, target_ratios, width, height, image_size):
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
    orig_width, orig_height = image.size
    aspect_ratio = orig_width / orig_height

    target_ratios = set(
        (i, j) for n in range(min_num, max_num + 1)
        for i in range(1, n + 1) for j in range(1, n + 1)
        if i * j <= max_num and i * j >= min_num
    )
    target_ratios = sorted(target_ratios, key=lambda x: x[0] * x[1])

    target_aspect_ratio = find_closest_aspect_ratio(
        aspect_ratio, target_ratios, orig_width, orig_height, image_size
    )

    target_width = image_size * target_aspect_ratio[0]
    target_height = image_size * target_aspect_ratio[1]
    blocks = target_aspect_ratio[0] * target_aspect_ratio[1]

    resized_img = image.resize((target_width, target_height))
    processed_images = []
    for i in range(blocks):
        box = (
            (i % (target_width // image_size)) * image_size,
            (i // (target_width // image_size)) * image_size,
            ((i % (target_width // image_size)) + 1) * image_size,
            ((i // (target_width // image_size)) + 1) * image_size,
        )
        processed_images.append(resized_img.crop(box))
    assert len(processed_images) == blocks
    if use_thumbnail and len(processed_images) != 1:
        processed_images.append(image.resize((image_size, image_size)))
    return processed_images


def preprocess_image_for_internvl(image, input_size=448, max_num=12):
    transform = build_transform(input_size=input_size)
    images = dynamic_preprocess(image, image_size=input_size, use_thumbnail=True, max_num=max_num)
    pixel_values = [transform(img) for img in images]
    return torch.stack(pixel_values)


# ──────────────────────────────────────────────
# Model loading
# ──────────────────────────────────────────────

def load_model():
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
# Inference — takes a pre-built prompt_text (already contains in-context block)
# ──────────────────────────────────────────────

def run_inference(model, tokenizer, image, prompt_text, use_image=True):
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
    args = get_cli_args(f"In-context evaluation: {MODEL_NAME}")
    samples = load_dataset_samples(args.max_samples)
    model, tokenizer = load_model()

    def inference_fn(image, prompt_text, use_image):
        return run_inference(model, tokenizer, image, prompt_text, use_image=use_image)

    run_incontext_eval(
        model_name=MODEL_NAME,
        is_vision_model=IS_VISION_MODEL,
        args=args,
        samples=samples,
        inference_fn=inference_fn,
    )


if __name__ == "__main__":
    main()
