#!/usr/bin/env python
"""In-context evaluation script for Phi-4-multimodal-instruct.

Runs all 3 in-context scenarios (base, subquestions, new_subquestions) per
sample in a single invocation. Loads the model once and reuses it across
scenarios.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from transformers import AutoModelForCausalLM, AutoProcessor
from common_incontext import (
    get_cli_args, load_dataset_samples, extract_answer,
    run_incontext_eval,
)

MODEL_NAME = "microsoft/Phi-4-multimodal-instruct"
IS_VISION_MODEL = True


def load_model():
    print(f"Loading model: {MODEL_NAME} ...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        device_map="cuda",
        trust_remote_code=True,
        torch_dtype="auto",
        _attn_implementation='eager',
    )
    processor = AutoProcessor.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        num_crops=16,
    )
    print("Model loaded successfully.")
    return model, processor


def run_inference(model, processor, image, prompt_text, use_image=True):
    try:
        if use_image and image is not None:
            content = f"<|image_1|>\n{prompt_text}"
            messages = [{"role": "user", "content": content}]
            prompt = processor.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = processor(prompt, [image], return_tensors="pt").to("cuda")
        else:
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

        generate_ids = generate_ids[:, inputs['input_ids'].shape[1]:]
        response = processor.batch_decode(
            generate_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        return extract_answer(response)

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
