"""Use a remote vLLM generator with the original TRL 0.22.2 training loop.

Only replaces model.generate. Prompt preparation, rewards, loss, sampling of
training examples, gradient accumulation, and optimizer stay in the trainer.
"""
from __future__ import annotations
import base64
import hashlib
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time
import uuid

import bitsandbytes as bnb
import requests
from safetensors.torch import save_file
import torch

from vllm_weights import adapter_parameter_map, inference_weight, collapse_image_tokens
from remote_sync import (
    FULL_TENSORS, FULL_WEIGHT_BYTES, LORA_PARAMETER_BYTES,
    LORA_PARAMETER_TENSORS, LORA_TARGET_TENSORS, LORA_TARGET_WEIGHT_BYTES,
    expected_transfer,
)


class GemmaVLLMBackend:
    def __init__(self, trainer, model, processor, output):
        self.trainer, self.model, self.processor = trainer, model, processor
        self.output = Path(output)
        self.session = requests.Session()
        self.url = os.environ.get('GEMMA_VLLM_URL', 'http://127.0.0.1:18081').rstrip('/')
        self.remote = os.environ.get('GEMMA_VLLM_REMOTE') == '1'
        health = self.session.get(self.url + '/health/', timeout=10)
        health.raise_for_status()
        self.server_info = health.json()
        from protocol import MODEL_REVISION
        if (Path(self.server_info["model"]).name != MODEL_REVISION
                or self.server_info["max_model_len"] != 8192
                or self.server_info["seed"] != 3407
                or self.server_info["packages"]["vllm"] != "0.19.1"
                or self.server_info["packages"]["transformers"] != "5.5.1"
                or bool(self.server_info.get('remote_mode')) != self.remote):
            raise RuntimeError(f"Unexpected vLLM server configuration: {self.server_info}")
        self.server_instance_id = self.server_info.get('instance_id')
        self.remote_initialized = False
        self.remote_run_id = uuid.uuid4().hex if self.remote else None
        if self.remote:
            self.ssh_target = os.environ.get('GEMMA_VLLM_SSH_TARGET', '')
            self.ssh_key = os.environ.get('GEMMA_VLLM_SSH_KEY', '')
            if (not re.fullmatch(r'[A-Za-z0-9_.-]+@[A-Za-z0-9_.-]+', self.ssh_target)
                    or not Path(self.ssh_key).is_file()):
                raise RuntimeError('Remote vLLM needs a valid SSH target and key')
            self.remote_dir = '/dev/shm/gemma-vllm-' + self.remote_run_id
            self.ssh('install', '-d', '-m', '700', self.remote_dir)
        self.temp = tempfile.TemporaryDirectory(prefix='gemma-vllm-', dir='/dev/shm')
        self.batch_images = None
        self.synced_step = None
        original_score = trainer._generate_and_score_completions

        def score(inputs):
            self.batch_images = [row['image'] for row in inputs]
            try:
                return original_score(inputs)
            finally:
                self.batch_images = None

        trainer._generate_and_score_completions = score
        self.original_generate = model.generate
        model.generate = self.generate

    def post(self, endpoint, payload):
        result = self.session.post(self.url + endpoint, json=payload, timeout=(10, 1800))
        if not result.ok:
            raise RuntimeError(f'{endpoint} returned HTTP {result.status_code}: {result.text[:300]}')
        return result.json()

    def ssh(self, *remote_words, stdin=None):
        # The remote arguments are generated identifiers and fixed commands only.
        command = ['ssh', '-i', self.ssh_key, '-o', 'BatchMode=yes',
                   '-o', 'StrictHostKeyChecking=yes', '-o', 'Compression=no',
                   self.ssh_target, ' '.join(remote_words)]
        subprocess.run(command, stdin=stdin, check=True, timeout=1800)

    def log(self, filename, value):
        with (self.output / filename).open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(value, ensure_ascii=False) + '\n')

    def upload_remote_chunk(self, filename, kind, index, expected_tensors, expected_bytes):
        remote_file = f'{self.remote_dir}/{kind}-{index:04d}.safetensors'
        with open(filename, 'rb') as stream:
            checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
            stream.seek(0)
            self.ssh('cat', '>', remote_file, stdin=stream)
        endpoint = '/sync/chunk/' if kind == 'chunk' else '/sync/lora_chunk/'
        result = self.post(endpoint, {
            'run_id': self.remote_run_id, 'global_step': self.trainer.state.global_step,
            'index': index, 'filename': remote_file, 'sha256': checksum})
        if result['tensors_loaded'] != [expected_tensors] or result['weight_bytes'] != expected_bytes:
            raise RuntimeError(f'Incomplete remote {kind} transfer: {result}')
        Path(filename).unlink()
        return result

    @torch.no_grad()
    def sync_remote_weights(self):
        started = time.perf_counter()
        wrappers = adapter_parameter_map(self.model)
        current = self.session.get(self.url + '/health/', timeout=10).json()
        if (current.get('model') != self.server_info.get('model')
                or current.get('packages') != self.server_info.get('packages')
                or not current.get('remote_mode')):
            raise RuntimeError('Remote vLLM server configuration changed')
        if current.get('instance_id') != self.server_instance_id:
            self.server_instance_id = current['instance_id']
            self.remote_initialized = False
        mode = 'full' if not self.remote_initialized else 'lora'
        smoke = self.output.name.startswith('smoke_')
        before = {n: p.detach().cpu().clone() for n, p in self.model.named_parameters()
                  if isinstance(p, bnb.nn.Params4bit)} if smoke else {}
        record = {'status': 'failed', 'global_step': self.trainer.state.global_step,
                  'run_id': self.remote_run_id, 'transfer_mode': mode,
                  'method': 'one_time_dequantized_base_then_fp32_lora_server_merge',
                  'parameter_tensors_sent': 0, 'four_bit_tensors_dequantized': 0,
                  'base_weight_bytes': 0, 'lora_parameter_tensors_sent': 0,
                  'lora_parameter_bytes': 0, 'lora_tensors_applied': 0,
                  'bytes_sent': 0, 'base_chunks_sent': 0, 'lora_chunks_sent': 0,
                  'nonzero_lora_B_tensors': sum(
                      bool(torch.count_nonzero(w.lora_B[a].weight).item())
                      for w in wrappers.values() for a in w.active_adapters)}
        filename = str(Path(self.temp.name) / 'weights.safetensors')
        try:
            params = []
            target_params = {}
            for name, param in self.model.named_parameters():
                name = name.removeprefix('base_model.model.').replace('.base_layer', '')
                if self.model.prefix in name or 'original_module' in name:
                    continue
                if 'modules_to_save' in name:
                    raise RuntimeError('Unexpected modules_to_save in language-only LoRA')
                group = 1 if 'language_model' in name and '.experts.' in name else 0 if 'language_model' in name else 2
                params.append((group, name, param))
                wrapper = wrappers.get(id(param))
                if wrapper is not None:
                    target_params[name] = (param, wrapper)
            metadata = []
            for name, (param, wrapper) in sorted(target_params.items()):
                adapter, = wrapper.active_adapters
                if not isinstance(param, bnb.nn.Params4bit) or param.quant_state is None:
                    raise RuntimeError(f'LoRA target is not a loaded 4-bit tensor: {name}')
                a = wrapper.lora_A[adapter].weight
                b = wrapper.lora_B[adapter].weight
                if a.dtype != torch.float32 or b.dtype != torch.float32:
                    raise RuntimeError(f'LoRA target is not FP32: {name}')
                base_shape = (list(param._original_shape) if type(wrapper).__name__ == 'ParamWrapper'
                              else [b.shape[0], a.shape[1]])
                metadata.append({'name': name, 'base_shape': base_shape,
                    'wrapper_type': type(wrapper).__name__,
                    'num_experts': int(getattr(wrapper, 'num_experts', 1)),
                    'swapped': bool(getattr(wrapper, '_did_swap_in_out_features', False)),
                    'fan_in_fan_out': bool(wrapper.fan_in_fan_out),
                    'scaling': float(wrapper.scaling[adapter]),
                    'a_shape': list(a.shape), 'b_shape': list(b.shape)})
            if (len(metadata) != LORA_TARGET_TENSORS
                    or sum(2 * math.prod(item['base_shape']) for item in metadata)
                    != LORA_TARGET_WEIGHT_BYTES):
                raise RuntimeError('Remote target shapes or count differ from the audited base run')
            begun = self.post('/sync/begin/', {'run_id': self.remote_run_id,
                'global_step': self.trainer.state.global_step, 'mode': mode,
                'target_metadata': metadata})
            if begun['instance_id'] != self.server_instance_id:
                raise RuntimeError('Remote server restarted during sync begin')

            if mode == 'full':
                chunk, chunk_bytes = {}, 0

                def flush_base():
                    nonlocal chunk, chunk_bytes
                    if not chunk:
                        return
                    save_file(chunk, filename)
                    self.upload_remote_chunk(filename, 'chunk', record['base_chunks_sent'],
                                             len(chunk), chunk_bytes)
                    record['base_chunks_sent'] += 1
                    chunk, chunk_bytes = {}, 0

                for _, name, param in sorted(params, key=lambda x: (x[0], x[1])):
                    data = inference_weight(param, None).cpu()
                    if name in target_params and list(data.shape) != next(
                            item['base_shape'] for item in metadata if item['name'] == name):
                        raise RuntimeError(f'Dequantized target shape differs: {name}')
                    size = data.numel() * data.element_size()
                    if chunk_bytes + size > 1024**3:
                        flush_base()
                    chunk[name] = data
                    chunk_bytes += size
                    record['parameter_tensors_sent'] += 1
                    record['four_bit_tensors_dequantized'] += isinstance(param, bnb.nn.Params4bit)
                    record['base_weight_bytes'] += size
                    record['bytes_sent'] += size
                flush_base()
                if (record['parameter_tensors_sent'] != FULL_TENSORS
                        or record['base_weight_bytes'] != FULL_WEIGHT_BYTES):
                    raise RuntimeError('Full base transfer inventory changed')

            chunk, chunk_bytes = {}, 0

            def flush_lora():
                nonlocal chunk, chunk_bytes
                if not chunk:
                    return
                save_file(chunk, filename)
                self.upload_remote_chunk(filename, 'lora', record['lora_chunks_sent'],
                                         len(chunk), chunk_bytes)
                record['lora_chunks_sent'] += 1
                chunk, chunk_bytes = {}, 0

            for name, (_, wrapper) in sorted(target_params.items()):
                adapter, = wrapper.active_adapters
                a = wrapper.lora_A[adapter].weight.detach().cpu().contiguous()
                b = wrapper.lora_B[adapter].weight.detach().cpu().contiguous()
                size = 4 * (a.numel() + b.numel())
                if chunk_bytes + size > 1024**3:
                    flush_lora()
                chunk[name + '::A'] = a
                chunk[name + '::B'] = b
                chunk_bytes += size
                record['lora_parameter_tensors_sent'] += 2
                record['lora_parameter_bytes'] += size
                record['bytes_sent'] += size
            flush_lora()
            if (record['lora_parameter_tensors_sent'] != LORA_PARAMETER_TENSORS
                    or record['lora_parameter_bytes'] != LORA_PARAMETER_BYTES):
                raise RuntimeError('FP32 LoRA parameter inventory changed')
            if smoke:
                changed = [n for n, p in self.model.named_parameters() if n in before
                           and not torch.equal(before[n], p.detach().cpu())]
                record['changed_base_tensors'] = changed
                if changed:
                    raise RuntimeError(f'Trainer base weights changed during sync: {changed[:3]}')
            committed = self.post('/sync/commit/', {'run_id': self.remote_run_id,
                'global_step': self.trainer.state.global_step})
            if (committed['status'] != 'ready' or committed['instance_id'] != self.server_instance_id
                    or committed['base_tensors_loaded'] != (FULL_TENSORS if mode == 'full' else 0)
                    or committed['lora_tensors_loaded'] != LORA_PARAMETER_TENSORS
                    or committed['lora_parameter_bytes'] != LORA_PARAMETER_BYTES
                    or committed['nonzero_b_targets'] != record['nonzero_lora_B_tensors']):
                raise RuntimeError(f'Remote server did not commit expected LoRA: {committed}')
            record['lora_tensors_applied'] = LORA_TARGET_TENSORS
            self.remote_initialized = True
            self.synced_step = self.trainer.state.global_step
            record['status'] = 'completed'
        except Exception as exc:
            record['error'] = f'{type(exc).__name__}: {exc}'
            raise
        finally:
            record['wall_seconds'] = time.perf_counter() - started
            self.log('vllm_weight_sync.jsonl', record)

    @torch.no_grad()
    def sync_weights(self):
        if self.remote:
            return self.sync_remote_weights()
        started = time.perf_counter()
        wrappers = adapter_parameter_map(self.model)
        if self.remote:
            current = self.session.get(self.url + '/health/', timeout=10).json()
            if (current.get('model') != self.server_info.get('model')
                    or current.get('packages') != self.server_info.get('packages')
                    or not current.get('remote_mode')):
                raise RuntimeError('Remote vLLM server configuration changed')
            if current.get('instance_id') != self.server_instance_id:
                self.server_instance_id = current['instance_id']
                self.remote_initialized = False
        mode = 'full' if not self.remote or not self.remote_initialized else 'lora_targets'
        smoke = self.output.name.startswith('smoke_')
        before = {n: p.detach().cpu().clone() for n,p in self.model.named_parameters()
                  if isinstance(p, bnb.nn.Params4bit)} if smoke else {}
        record = {'status': 'failed', 'global_step': self.trainer.state.global_step,
                  'transfer_mode': mode, 'run_id': self.remote_run_id,
                  'method': 'dequantize_plus_lora_no_merge', 'parameter_tensors_sent': 0,
                  'four_bit_tensors_dequantized': 0, 'lora_tensors_applied': 0,
                  'bytes_sent': 0, 'nonzero_lora_B_tensors': sum(
                      bool(torch.count_nonzero(w.lora_B[a].weight).item())
                      for w in wrappers.values() for a in w.active_adapters)}
        chunk, chunk_bytes = {}, 0
        filename = str(Path(self.temp.name) / 'weights.safetensors')
        chunk_index = 0

        def flush():
            nonlocal chunk, chunk_bytes, chunk_index
            if not chunk:
                return
            save_file(chunk, filename)
            if self.remote:
                remote_file = f'{self.remote_dir}/chunk-{chunk_index:04d}.safetensors'
                with open(filename, 'rb') as stream:
                    checksum = hashlib.file_digest(stream, 'sha256').hexdigest()
                    stream.seek(0)
                    self.ssh('cat', '>', remote_file, stdin=stream)
                result = self.post('/sync/chunk/', {
                    'run_id': self.remote_run_id, 'global_step': self.trainer.state.global_step,
                    'index': chunk_index, 'filename': remote_file, 'sha256': checksum})
                if result['weight_bytes'] != chunk_bytes:
                    raise RuntimeError(f'Remote chunk byte count differs: {result}')
            else:
                result = self.post('/weights/', {'filename': filename})
            if result['tensors_loaded'] != [len(chunk)]:
                raise RuntimeError(f'Incomplete single-GPU weight transfer: {result}')
            Path(filename).unlink()
            chunk, chunk_bytes = {}, 0
            chunk_index += 1

        try:
            params = []
            for name, param in self.model.named_parameters():
                name = name.removeprefix('base_model.model.').replace('.base_layer', '')
                if self.model.prefix in name or 'original_module' in name:
                    continue
                if 'modules_to_save' in name:
                    raise RuntimeError('Unexpected modules_to_save in language-only LoRA')
                group = 1 if 'language_model' in name and '.experts.' in name else 0 if 'language_model' in name else 2
                params.append((group, name, param))
            target_names = sorted(name for _, name, param in params if id(param) in wrappers)
            if self.remote:
                expected_tensors, expected_bytes = expected_transfer(mode)
                if len(target_names) != expected_transfer('lora_targets')[0]:
                    raise RuntimeError('Remote LoRA target count changed')
                self.post('/sync/begin/', {'run_id': self.remote_run_id,
                    'global_step': self.trainer.state.global_step, 'mode': mode,
                    'target_names': target_names})
            for _, name, param in sorted(params, key=lambda x: (x[0], x[1])):
                wrapper = wrappers.get(id(param))
                if mode == 'lora_targets' and wrapper is None:
                    continue
                data = inference_weight(param, wrapper).cpu()
                size = data.numel() * data.element_size()
                if chunk_bytes + size > 1024**3:
                    flush()
                chunk[name] = data
                chunk_bytes += size
                record['parameter_tensors_sent'] += 1
                record['four_bit_tensors_dequantized'] += isinstance(param, bnb.nn.Params4bit)
                record['lora_tensors_applied'] += wrapper is not None
                record['bytes_sent'] += size
            flush()
            if record['lora_tensors_applied'] != len(wrappers):
                raise RuntimeError('Not all LoRA targets were transferred')
            if self.remote and (record['parameter_tensors_sent'] != expected_tensors
                                or record['bytes_sent'] != expected_bytes):
                raise RuntimeError(f'Remote transfer inventory changed: {record}')
            if smoke:
                changed = [n for n,p in self.model.named_parameters() if n in before
                           and not torch.equal(before[n],p.detach().cpu())]
                record['changed_base_tensors'] = changed
                if changed:
                    raise RuntimeError(f'Trainer base weights changed during sync: {changed[:3]}')
            if self.remote:
                committed = self.post('/sync/commit/', {'run_id': self.remote_run_id,
                    'global_step': self.trainer.state.global_step})
                if (committed['status'] != 'ready' or committed['instance_id'] != self.server_instance_id
                        or committed['tensors_loaded'] != expected_tensors
                        or committed['weight_bytes'] != expected_bytes):
                    raise RuntimeError(f'Remote server did not commit expected weights: {committed}')
                self.remote_initialized = True
                record['chunks_sent'] = chunk_index
            else:
                self.post('/reset_prefix_cache/', {})
            self.synced_step = self.trainer.state.global_step
            record['status'] = 'completed'
        except Exception as exc:
            record['error'] = f'{type(exc).__name__}: {exc}'
            raise
        finally:
            record['wall_seconds'] = time.perf_counter()-started
            self.log('vllm_weight_sync.jsonl', record)

    @torch.no_grad()
    def generate(self, input_ids, attention_mask, generation_config, **kwargs):
        if self.batch_images is None:
            raise RuntimeError('Remote generation requires a captured training image batch')
        if len(self.batch_images) != 16 or len(input_ids) != 16:
            raise RuntimeError('Locked generation batch must contain 16 completions')
        if generation_config.max_new_tokens != 4096 or generation_config.temperature != 1.0:
            raise RuntimeError('Locked generation settings changed')
        if self.synced_step != self.trainer.state.global_step:
            self.sync_weights()
        ids = [row[mask.bool()].tolist() for row,mask in zip(input_ids,attention_mask,strict=True)]
        if any(len(row)>4096 for row in ids):
            raise RuntimeError('Prompt exceeds locked 4096 cap')
        for start in (0,8):
            if any(row != ids[start] for row in ids[start:start+8]):
                raise RuntimeError('GRPO prompt groups are not eight identical copies')
        tokenizer = self.processor.tokenizer
        boi,image,eoi = tokenizer.convert_tokens_to_ids(
            [self.processor.boi_token,self.processor.image_token,self.processor.eoi_token])
        prompts = [collapse_image_tokens(row,boi,image,eoi) for row in ids[::8]]
        images = []
        for img in self.batch_images[::8]:
            buffer=BytesIO()
            img.save(buffer,format='PNG')
            images.append(base64.b64encode(buffer.getvalue()).decode('ascii'))
        seed = 3407 + self.trainer.state.global_step
        started = time.perf_counter()
        result = self.post('/generate/', {'prompts':prompts,'images':images,'n':8,
                                         'seed':seed,'max_tokens':4096,'temperature':1.0,
                                         'run_id': self.remote_run_id,
                                         'global_step': self.trainer.state.global_step})
        expanded = [row for row in result['prompt_ids'] for _ in range(8)]
        completion_ids = result['completion_ids']
        record = {'global_step':self.trainer.state.global_step,'seed':seed,
                  'wall_seconds':time.perf_counter()-started,'prompt_ids_match':expanded==ids,
                  'prompt_tokens':[len(row) for row in ids],
                  'server_prompt_tokens':[len(row) for row in expanded],
                  'completion_tokens':[len(row) for row in completion_ids],
                  'finish_reasons':result['finish_reasons'],
                  'raw_completions':tokenizer.batch_decode(completion_ids,skip_special_tokens=False)}
        self.log('vllm_generations.jsonl',record)
        if expanded != ids or len(completion_ids)!=16:
            raise RuntimeError('Server and trainer prompts/batch differ')
        max_length=max(map(len,completion_ids))
        padded=input_ids.new_full((16,max_length),tokenizer.pad_token_id)
        for index,row in enumerate(completion_ids):
            padded[index,:len(row)]=input_ids.new_tensor(row)
        return torch.cat([input_ids,padded],dim=1)

    def probe_updated_model(self):
        from PIL import Image
        from protocol import train_prompt
        prompt = self.processor.apply_chat_template(
            train_prompt("What is two plus two? Answer with a number."), tokenize=False,
            add_generation_prompt=True, enable_thinking=False)
        ids = self.processor.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        buffer = BytesIO()
        Image.new("RGB", (512, 512), "white").save(buffer, format="PNG")
        result = self.post("/generate/", {"prompts": [ids],
            "images": [base64.b64encode(buffer.getvalue()).decode("ascii")],
            "n": 1, "seed": 3407, "max_tokens": 16, "temperature": 0.0,
            "run_id": self.remote_run_id, "global_step": self.trainer.state.global_step})
        raw = self.processor.tokenizer.decode(result["completion_ids"][0], skip_special_tokens=False)
        record = {"diagnostic": "arithmetic_with_blank_image", "raw_completion": raw,
                  "global_step": self.trainer.state.global_step, "max_tokens": 16}
        self.log("vllm_post_training_probe.jsonl", record)
        if not raw.strip().startswith("4"):
            raise RuntimeError(f"Updated vLLM model failed arithmetic probe: {raw!r}")
        return record

    def close(self):
        self.model.generate=self.original_generate
        self.session.close()
        self.temp.cleanup()
        if self.remote:
            try:
                self.ssh('rmdir', self.remote_dir)
            except (OSError, subprocess.SubprocessError):
                pass
