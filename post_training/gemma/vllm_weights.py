"""Build inference weights without mutating QLoRA training storage."""
import torch
import bitsandbytes as bnb
from peft.tuners.lora.layer import LoraLayer, ParamWrapper

def adapter_parameter_map(model):
    """Map actual base parameter identity to its LoRA wrapper (also nested MoE)."""
    result = {}
    for module in model.modules():
        if not isinstance(module, LoraLayer):
            continue
        if module.merged or module.disable_adapters:
            raise RuntimeError("Weight sync requires active, unmerged LoRA adapters")
        base = module.get_base_layer()
        param = getattr(base, module.parameter_name) if isinstance(module, ParamWrapper) else base.weight
        if id(param) in result:
            raise RuntimeError("Multiple wrappers target the same parameter")
        result[id(param)] = module
    return result


@torch.no_grad()
def inference_weight(param, wrapper=None):
    if isinstance(param, bnb.nn.Params4bit):
        if param.quant_state is None:
            raise RuntimeError("Missing quantization state")
        # The pinned Gemma tensors use ordinary (unsliced) bitsandbytes state.
        data = bnb.functional.dequantize_4bit(param.data, quant_state=param.quant_state).to(torch.bfloat16)
        data = data.reshape(getattr(param, "_original_shape", data.shape))
    else:
        data = param.detach().to(torch.bfloat16)
    if wrapper is not None:
        # clone is essential for BF16 base tensors: .to() may alias the source.
        data = data.clone()
        for adapter in wrapper.active_adapters:
            if adapter not in wrapper.lora_A:
                raise RuntimeError(f"Unsupported adapter: {adapter}")
            if wrapper.use_dora.get(adapter, False) or wrapper.lora_bias.get(adapter, False):
                raise RuntimeError("DoRA and LoRA biases are not supported by this transfer")
            delta = wrapper.get_delta_weight(adapter)
            if data.shape != delta.shape:
                raise RuntimeError(f"LoRA delta shape {delta.shape} != base {data.shape}")
            data.add_(delta.to(device=data.device, dtype=data.dtype))
    return data.contiguous()


def collapse_image_tokens(ids, boi, image, eoi):
    """Undo HF image expansion before vLLM performs its own expansion."""
    result = []
    i = 0
    while i < len(ids):
        if ids[i] != boi:
            result.append(ids[i])
            i += 1
            continue
        end = i + 1
        while end < len(ids) and ids[end] == image:
            end += 1
        if end == i + 1 or end >= len(ids) or ids[end] != eoi:
            raise RuntimeError("Unexpected Gemma image token span")
        result.append(image)
        i = end + 1
    return result

