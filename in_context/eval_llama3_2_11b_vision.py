#!/usr/bin/env python
"""In-context evaluation script for Llama 3.2 11B Vision Instruct.

Runs all 3 in-context scenarios (base, subquestions, new_subquestions) per
sample, loading the model once.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from common_incontext import (
    get_cli_args, load_dataset_samples, extract_answer,
    run_incontext_eval,
)

MODEL_NAME = "meta-llama/Llama-3.2-11B-Vision-Instruct"
IS_VISION_MODEL = True


def load_model():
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


def run_inference(model, processor, image, prompt_text, use_image=True):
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

        response_text = processor.decode(
            output[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True
        )
        return extract_answer(response_text)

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
