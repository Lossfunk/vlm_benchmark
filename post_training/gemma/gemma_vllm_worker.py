"""vLLM worker extension for local, synchronous BF16 weight transfers."""
from pathlib import Path
import os
from safetensors import safe_open
import torch

from remote_sync import merge_lora_weight


def validate_transfer_path(filename):
    path = Path(filename).resolve(strict=True)
    if path.parent.parent != Path('/dev/shm') or not path.parent.name.startswith('gemma-vllm-'):
        raise ValueError('Weight transfer must use a dedicated local shared-memory directory')
    if path.stat().st_uid != os.getuid() or path.parent.stat().st_uid != os.getuid():
        raise ValueError('Transfer file is not owned by this user')
    return path


class GemmaWeightWorker:
    def load_gemma_weight_chunk(self, filename, capture_names=None):
        path = validate_transfer_path(filename)
        capture = set(capture_names or ())
        if capture and not hasattr(self, 'gemma_base_weights'):
            self.gemma_base_weights = {}
        with safe_open(str(path), framework='pt', device='cpu') as weights:
            # Preserve the explicit ordering across language, experts, and vision.
            names = sorted(weights.keys(), key=lambda n: (
                1 if 'language_model' in n and '.experts.' in n else 0 if 'language_model' in n else 2, n))
            for name in names:
                cpu_tensor = weights.get_tensor(name)
                if name in capture:
                    if name in self.gemma_base_weights:
                        raise RuntimeError(f'Duplicate captured base weight: {name}')
                    # The Safetensors file is removed after acknowledgement.
                    self.gemma_base_weights[name] = cpu_tensor.clone()
                tensor = cpu_tensor.to(self.device)
                self.model_runner.model.load_weights([(name, tensor)])
                del tensor
        return len(names)

    @torch.no_grad()
    def load_gemma_lora_chunk(self, filename, target_metadata):
        path = validate_transfer_path(filename)
        if not hasattr(self, 'gemma_base_weights'):
            raise RuntimeError('LoRA update requires captured trainer base weights')
        loaded = 0
        nonzero_b = 0
        with safe_open(str(path), framework='pt', device='cpu') as weights:
            keys = set(weights.keys())
            names = {key[:-3] for key in keys if key.endswith('::A')}
            if keys != {name + suffix for name in names for suffix in ('::A', '::B')}:
                raise RuntimeError('LoRA chunk contains incomplete A/B pairs')
            for name in sorted(names):
                if name not in target_metadata or name not in self.gemma_base_weights:
                    raise RuntimeError(f'Unknown LoRA target: {name}')
                a = weights.get_tensor(name + '::A').to(self.device)
                b = weights.get_tensor(name + '::B').to(self.device)
                nonzero_b += bool(torch.count_nonzero(b).item())
                merged = merge_lora_weight(
                    self.gemma_base_weights[name].to(self.device), a, b,
                    target_metadata[name])
                self.model_runner.model.load_weights([(name, merged)])
                loaded += 1
                del a, b, merged
        return {'targets_loaded': loaded, 'nonzero_b_targets': nonzero_b}
