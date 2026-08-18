#!/usr/bin/env python
"""In-context evaluation script for LLaVA-OneVision 1.5 8B Instruct.

Runs all 3 in-context scenarios (base, subquestions, new_subquestions) per
sample, loading the model once. Uses the Qwen-style message format via
``qwen_vl_utils.process_vision_info``.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from common_incontext import (
    get_cli_args, load_dataset_samples, extract_answer,
    run_incontext_eval,
)

MODEL_NAME = "lmms-lab/LLaVA-OneVision-1.5-8B-Instruct"
IS_VISION_MODEL = True


def load_model():
    from transformers import AutoModelForCausalLM, AutoProcessor

    print(f"Loading model: {MODEL_NAME} ...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    model.eval()

    processor = AutoProcessor.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        min_pixels=256 * 28 * 28,
        max_pixels=1280 * 28 * 28,
    )
    print("Model loaded successfully.")
    return model, processor


def run_inference(model, processor, image, prompt_text, use_image=True):
    from qwen_vl_utils import process_vision_info

    try:
        if use_image and image is not None:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": prompt_text},
                    ],
                },
            ]
        else:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt_text},
                    ],
                },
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
    args = get_cli_args(f"In-context evaluation: {MODEL_NAME}")
    samples = load_dataset_samples(args.max_samples)
    model, processor = load_model()

    def inference_fn(image, prompt_text, use_image):
        return run_inference(model, processor, image, prompt_text, use_image=use_image)

    run_incontext_eval(
        model_name=MODEL_NAME,
        is_vision_model=IS_VISION_MODEL,
        args=args,
        samples=samples,
        inference_fn=inference_fn,
    )


if __name__ == "__main__":
    main()
