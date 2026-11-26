"""Pinned inventory and exact LoRA arithmetic for remote Gemma 4 generation."""

from __future__ import annotations

import torch

FULL_TENSORS = 981
FULL_WEIGHT_BYTES = 51_611_867_744
LORA_TARGET_TENSORS = 265
LORA_TARGET_WEIGHT_BYTES = 48_966_860_800
LORA_PARAMETER_TENSORS = 530
LORA_PARAMETER_BYTES = 1_977_507_840
# The embedding tensor alone exceeds 1 GiB; the writer never splits a tensor.
MAX_CHUNK_FILE_BYTES = 2_000_000_000


def expected_transfer(mode: str) -> tuple[int, int]:
    if mode == "full":
        return FULL_TENSORS, FULL_WEIGHT_BYTES
    if mode == "lora":
        return LORA_PARAMETER_TENSORS, LORA_PARAMETER_BYTES
    raise ValueError(f"Unknown weight transfer mode: {mode}")


@torch.no_grad()
def merge_lora_weight(base: torch.Tensor, a: torch.Tensor, b: torch.Tensor,
                      metadata: dict) -> torch.Tensor:
    """Apply PEFT Linear/ParamWrapper delta in place to a fresh BF16 GPU copy."""
    if base.dtype != torch.bfloat16 or a.dtype != torch.float32 or b.dtype != torch.float32:
        raise ValueError('Expected BF16 base and FP32 LoRA matrices')
    if list(base.shape) != metadata['base_shape'] or list(a.shape) != metadata['a_shape'] \
            or list(b.shape) != metadata['b_shape']:
        raise ValueError('LoRA target shape mismatch')
    result = base
    scaling = metadata['scaling']
    experts = metadata['num_experts']
    if experts == 1:
        delta = b @ a
        if metadata['fan_in_fan_out']:
            delta = delta.T
        result.add_((delta * scaling).to(result.dtype))
        return result
    if metadata['fan_in_fan_out'] or result.shape[0] != experts:
        raise ValueError('Unexpected fused expert layout')
    a_experts = a.reshape(experts, -1, a.shape[-1])
    b_experts = b.reshape(b.shape[0], -1, experts)
    equation = 'ore,eri->eoi' if metadata['swapped'] else 'ore,eri->eio'
    delta = torch.einsum(equation, b_experts, a_experts) * scaling
    result.add_(delta.to(result.dtype))
    return result
