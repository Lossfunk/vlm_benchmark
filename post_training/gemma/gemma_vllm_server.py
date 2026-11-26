"""Local vLLM generation server; runs in an environment without Unsloth/TRL."""
import importlib.metadata as metadata
import argparse
import base64
import hashlib
from io import BytesIO
import math
import os
import threading
import uuid

from fastapi import FastAPI, HTTPException
from PIL import Image
from pydantic import BaseModel
from safetensors import safe_open
import uvicorn
from vllm import LLM, SamplingParams

from gemma_vllm_worker import validate_transfer_path
from remote_sync import (
    FULL_TENSORS, FULL_WEIGHT_BYTES, LORA_PARAMETER_BYTES,
    LORA_PARAMETER_TENSORS, LORA_TARGET_TENSORS, LORA_TARGET_WEIGHT_BYTES,
    MAX_CHUNK_FILE_BYTES,
)


class WeightChunk(BaseModel):
    filename: str


class Generation(BaseModel):
    prompts: list[list[int]]
    images: list[str]
    n: int = 8
    seed: int
    max_tokens: int = 4096
    temperature: float = 1.0
    run_id: str | None = None
    global_step: int | None = None


class SyncBegin(BaseModel):
    run_id: str
    global_step: int
    mode: str
    target_metadata: list[dict]


class SyncChunk(BaseModel):
    run_id: str
    global_step: int
    index: int
    filename: str
    sha256: str


class SyncCommit(BaseModel):
    run_id: str
    global_step: int


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--port', type=int, default=18081)
    args = parser.parse_args()
    llm = LLM(model=args.model, dtype='bfloat16', max_model_len=8192,
              gpu_memory_utilization=0.90, enforce_eager=True, seed=3407,
              worker_extension_cls='gemma_vllm_worker.GemmaWeightWorker')
    app = FastAPI()
    lock = threading.Lock()
    instance_id = uuid.uuid4().hex
    remote_mode = os.environ.get('GEMMA_VLLM_REMOTE') == '1'
    state = {'phase': 'empty', 'run_id': None, 'step': None, 'mode': None,
             'target_metadata': {}, 'base_names_seen': set(), 'base_chunks': 0,
             'base_tensors': 0, 'base_bytes': 0, 'lora_names_seen': set(),
             'lora_chunks': 0, 'lora_tensors': 0, 'lora_bytes': 0,
             'nonzero_b_targets': 0}

    @app.get('/health/')
    def health():
        return {'status': 'ok', 'model': args.model, 'seed': 3407, 'max_model_len': 8192,
                'remote_mode': remote_mode, 'instance_id': instance_id,
                'sync_phase': state['phase'], 'ready_step': state['step'] if state['phase'] == 'ready' else None,
                'packages': {p: metadata.version(p) for p in ('vllm', 'torch', 'transformers')}}

    @app.post('/weights/')
    def weights(chunk: WeightChunk):
        if remote_mode:
            raise HTTPException(409, 'Use the remote sync transaction')
        path = validate_transfer_path(chunk.filename)
        with lock:
            counts = llm.collective_rpc('load_gemma_weight_chunk', args=(str(path),))
        return {'tensors_loaded': counts}

    @app.post('/reset_prefix_cache/')
    def reset():
        if remote_mode:
            raise HTTPException(409, 'Remote cache reset is part of sync commit')
        with lock:
            llm.reset_prefix_cache()
        return {'status': 'ok'}

    @app.post('/sync/begin/')
    def sync_begin(request: SyncBegin):
        if not remote_mode:
            raise HTTPException(409, 'Remote sync is disabled')
        if len(request.run_id) != 32 or any(c not in '0123456789abcdef' for c in request.run_id):
            raise HTTPException(400, 'Invalid run identifier')
        if request.global_step < 0 or request.mode not in ('full', 'lora'):
            raise HTTPException(400, 'Invalid sync step or mode')
        target_metadata = {item.get('name'): item for item in request.target_metadata}
        if (len(target_metadata) != LORA_TARGET_TENSORS
                or len(request.target_metadata) != len(target_metadata)
                or sum(2 * math.prod(item.get('base_shape', []))
                       for item in target_metadata.values()) != LORA_TARGET_WEIGHT_BYTES):
            raise HTTPException(400, 'Unexpected LoRA target set')
        names = set(target_metadata)
        with lock:
            if state['phase'] == 'syncing':
                raise HTTPException(409, 'Incomplete previous sync; restart the server')
            if request.mode == 'lora':
                if (state['phase'] != 'ready' or state['run_id'] != request.run_id
                        or request.global_step <= state['step']
                        or target_metadata != state['target_metadata']):
                    raise HTTPException(409, 'LoRA update lacks a matching completed full sync')
            elif state['phase'] != 'empty':
                raise HTTPException(409, 'Full sync requires a fresh server')
            state.update(phase='syncing', run_id=request.run_id, step=request.global_step,
                         mode=request.mode, target_metadata=target_metadata,
                         base_names_seen=set(), base_chunks=0, base_tensors=0,
                         base_bytes=0, lora_names_seen=set(), lora_chunks=0,
                         lora_tensors=0, lora_bytes=0, nonzero_b_targets=0)
        return {'status': 'syncing', 'instance_id': instance_id, 'mode': request.mode}

    @app.post('/sync/chunk/')
    def sync_chunk(request: SyncChunk):
        if not remote_mode:
            raise HTTPException(409, 'Remote sync is disabled')
        with lock:
            if (state['phase'] != 'syncing' or state['mode'] != 'full'
                    or state['run_id'] != request.run_id
                    or state['step'] != request.global_step or request.index != state['base_chunks']):
                raise HTTPException(409, 'Unexpected sync chunk')
            path = validate_transfer_path(request.filename)
            if (path.parent.name != 'gemma-vllm-' + request.run_id
                    or path.name != f'chunk-{request.index:04d}.safetensors'
                    or path.stat().st_size > MAX_CHUNK_FILE_BYTES):
                raise HTTPException(400, 'Invalid staged chunk')
            with path.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            if digest != request.sha256:
                raise HTTPException(400, 'Chunk checksum mismatch; restart server')
            with safe_open(str(path), framework='pt', device='cpu') as weights:
                names = set(weights.keys())
                if names & state['base_names_seen'] or not names:
                    raise HTTPException(400, 'Duplicate or empty weight chunk')
                if any(weights.get_slice(name).get_dtype() != 'BF16' for name in names):
                    raise HTTPException(400, 'Weight chunk is not BF16')
                weight_bytes = sum(2 * math.prod(weights.get_slice(name).get_shape()) for name in names)
            counts = llm.collective_rpc('load_gemma_weight_chunk',
                                        args=(str(path), tuple(state['target_metadata'])))
            if counts != [len(names)]:
                raise RuntimeError(f'Incomplete server load: {counts} versus {len(names)}')
            state['base_names_seen'].update(names)
            state['base_chunks'] += 1
            state['base_tensors'] += len(names)
            state['base_bytes'] += weight_bytes
            path.unlink()
            return {'status': 'loaded', 'tensors_loaded': counts, 'weight_bytes': weight_bytes,
                    'chunks_loaded': state['base_chunks']}

    @app.post('/sync/lora_chunk/')
    def sync_lora_chunk(request: SyncChunk):
        if not remote_mode:
            raise HTTPException(409, 'Remote sync is disabled')
        with lock:
            if (state['phase'] != 'syncing' or state['run_id'] != request.run_id
                    or state['step'] != request.global_step or request.index != state['lora_chunks']):
                raise HTTPException(409, 'Unexpected LoRA chunk')
            if state['mode'] == 'full' and (state['base_tensors'] != FULL_TENSORS
                                           or state['base_bytes'] != FULL_WEIGHT_BYTES):
                raise HTTPException(409, 'LoRA update cannot precede complete base sync')
            path = validate_transfer_path(request.filename)
            if (path.parent.name != 'gemma-vllm-' + request.run_id
                    or path.name != f'lora-{request.index:04d}.safetensors'
                    or path.stat().st_size > MAX_CHUNK_FILE_BYTES):
                raise HTTPException(400, 'Invalid staged LoRA chunk')
            with path.open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            if digest != request.sha256:
                raise HTTPException(400, 'LoRA chunk checksum mismatch; restart server')
            with safe_open(str(path), framework='pt', device='cpu') as weights:
                keys = set(weights.keys())
                names = {key[:-3] for key in keys if key.endswith('::A')}
                if (not names or keys != {name + suffix for name in names for suffix in ('::A', '::B')}
                        or names & state['lora_names_seen']
                        or not names <= set(state['target_metadata'])):
                    raise HTTPException(400, 'LoRA chunk contains missing, duplicate, or unknown pairs')
                if any(weights.get_slice(key).get_dtype() != 'F32' for key in keys):
                    raise HTTPException(400, 'LoRA parameters must be FP32')
                lora_bytes = sum(4 * math.prod(weights.get_slice(key).get_shape()) for key in keys)
            results = llm.collective_rpc('load_gemma_lora_chunk',
                args=(str(path), {name: state['target_metadata'][name] for name in names}))
            if len(results) != 1 or results[0]['targets_loaded'] != len(names):
                raise RuntimeError(f'Incomplete LoRA load: {results}')
            state['lora_names_seen'].update(names)
            state['lora_chunks'] += 1
            state['lora_tensors'] += len(keys)
            state['lora_bytes'] += lora_bytes
            state['nonzero_b_targets'] += results[0]['nonzero_b_targets']
            path.unlink()
            return {'status': 'loaded', 'tensors_loaded': [len(keys)],
                    'weight_bytes': lora_bytes, 'chunks_loaded': state['lora_chunks'],
                    'nonzero_b_targets': results[0]['nonzero_b_targets']}

    @app.post('/sync/commit/')
    def sync_commit(request: SyncCommit):
        if not remote_mode:
            raise HTTPException(409, 'Remote sync is disabled')
        with lock:
            if (state['phase'] != 'syncing' or state['run_id'] != request.run_id
                    or state['step'] != request.global_step):
                raise HTTPException(409, 'No matching sync to commit')
            if state['mode'] == 'full' and (state['base_tensors'] != FULL_TENSORS
                    or state['base_bytes'] != FULL_WEIGHT_BYTES
                    or not set(state['target_metadata']) <= state['base_names_seen']):
                raise HTTPException(409, 'Base sync incomplete; restart the server')
            if (state['lora_tensors'] != LORA_PARAMETER_TENSORS
                    or state['lora_bytes'] != LORA_PARAMETER_BYTES
                    or state['lora_names_seen'] != set(state['target_metadata'])):
                raise HTTPException(409, 'LoRA sync incomplete; restart the server')
            llm.reset_prefix_cache()
            state['phase'] = 'ready'
            return {'status': 'ready', 'instance_id': instance_id, 'run_id': state['run_id'],
                    'global_step': state['step'], 'mode': state['mode'],
                    'base_tensors_loaded': state['base_tensors'], 'base_weight_bytes': state['base_bytes'],
                    'lora_tensors_loaded': state['lora_tensors'], 'lora_parameter_bytes': state['lora_bytes'],
                    'chunks_loaded': state['base_chunks'] + state['lora_chunks'],
                    'nonzero_b_targets': state['nonzero_b_targets']}

    @app.post('/generate/')
    def generate(request: Generation):
        if len(request.prompts) != len(request.images):
            raise ValueError('One image per prompt required')
        inputs = []
        for ids, encoded in zip(request.prompts, request.images, strict=True):
            image = Image.open(BytesIO(base64.b64decode(encoded))).convert('RGB')
            if image.size != (512, 512):
                raise ValueError('Locked image size is 512 by 512')
            inputs.append({'prompt_token_ids': ids, 'multi_modal_data': {'image': image}})
        params = SamplingParams(n=request.n, seed=request.seed, temperature=request.temperature,
                                top_p=1.0, top_k=-1, min_p=0.0, repetition_penalty=1.0,
                                max_tokens=request.max_tokens)
        with lock:
            if remote_mode and (state['phase'] != 'ready' or request.run_id != state['run_id']
                                or request.global_step != state['step']):
                raise HTTPException(409, 'Generation requested without matching synced weights')
            outputs = llm.generate(inputs, params, use_tqdm=True)
        return {'prompt_ids': [list(o.prompt_token_ids) for o in outputs],
                'completion_ids': [list(c.token_ids) for o in outputs for c in o.outputs],
                'finish_reasons': [c.finish_reason for o in outputs for c in o.outputs]}

    uvicorn.run(app, host='127.0.0.1', port=args.port)


if __name__ == '__main__':
    main()
