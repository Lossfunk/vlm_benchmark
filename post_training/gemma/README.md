# Gemma 4 GRPO training

This directory trains one LoRA adapter per condition (`base`, `subques`,
`chat`, `direct`) on the pinned 440-row training split of
`yobro4619/final_common_train`. It loads the instruction checkpoint
`unsloth/gemma-4-26B-A4B-it` at revision
`60941ad6341d0b7af91277ff25c4175f08b56819`. The trainer records the dataset
revision, package versions, code hashes, and trainable parameters in its run
manifest.

Training uses 4-bit QLoRA with the vision tower frozen, LoRA rank and alpha
16, and dropout 0 for compatibility with Gemma's fused MoE experts. It uses
512 × 512 images, a per-device batch of 8, gradient accumulation of 2, eight
completions per prompt, and 4096-token prompt and completion limits. The
trainer uses the shared benchmark answer matching rules with Gemma's native
thought delimiter (`<channel|>`) and adds no VQA system instruction during
training. A full run takes 660 optimizer steps across three epochs and saves
checkpoints every 50 steps and at step 660.

## Environments

Use Python 3.11 on Linux. Run the trainer on one CUDA device and use a second
device for the BF16 vLLM server. The remote setup used an RTX A6000 (48 GB)
for the trainer and an RTX PRO 6000 (96 GB) for rollouts.

From this directory, install the trainer and server dependencies in separate
environments. Install CUDA wheels suitable for the driver and GPU. The
following trainer commands select CUDA 12.8 wheels, as used in the training
environment.

```bash
python3.11 -m venv .venv/trainer
.venv/trainer/bin/python -m pip install --index-url https://download.pytorch.org/whl/cu128 \
  torch==2.10.0 torchvision==0.25.0 xformers==0.0.35
.venv/trainer/bin/python -m pip install -r requirements-trainer.txt

python3.11 -m venv .venv/server
.venv/server/bin/python -m pip install -r requirements-vllm.txt
```

## Smoke test and train

In the server shell, download the pinned snapshot and start vLLM on its
allocated GPU. Adjust the device index to match your allocation.

```bash
snapshot=$(.venv/server/bin/python -c \
  'from huggingface_hub import snapshot_download; print(snapshot_download("unsloth/gemma-4-26B-A4B-it", revision="60941ad6341d0b7af91277ff25c4175f08b56819"))')
CUDA_VISIBLE_DEVICES=1 .venv/server/bin/python gemma_vllm_server.py --model "$snapshot"
```

For a separate server host, run that shell in the same repository directory
on the server, with `GEMMA_VLLM_REMOTE=1` in both shells. Set
`GEMMA_VLLM_SSH_TARGET` to the server's `user@host` and
`GEMMA_VLLM_SSH_KEY` to the private key path in the trainer shell. Open an
SSH forward from the trainer's loopback port to the server's loopback port:

```bash
ssh -N -i "$GEMMA_VLLM_SSH_KEY" -o ExitOnForwardFailure=yes \
  -L 127.0.0.1:18081:127.0.0.1:18081 "$GEMMA_VLLM_SSH_TARGET"
```

Keep the tunnel running while training. The backend stages weight chunks
under `/dev/shm`. With remote vLLM it transfers chunks to the server over
SSH. The server binds to loopback.

With the server ready, run the two-step smoke test in the trainer shell.
The validator reloads the saved adapter, generates an answer to one held-out
image question before and after attaching it, and writes the gate manifest.

```bash
export CUDA_VISIBLE_DEVICES=0
smoke_dir="outputs/runs/smoke_base_$(date -u +%Y%m%dT%H%M%SZ)"
.venv/trainer/bin/python train.py --variant base --vllm_server --smoke --output_dir "$smoke_dir"
.venv/trainer/bin/python smoke_validate.py --adapter "$smoke_dir/final_adapter"
```

Restart the server before each full run. Select one condition at a time.

```bash
.venv/trainer/bin/python train.py --variant base --vllm_server
```

Each run writes to `outputs/runs/<variant>/` by default, including
`manifest.json`, `checkpoints/`, and `final_adapter/`. To continue an
interrupted run, pass the exact checkpoint path under that run with
`--resume_from_checkpoint`. The trainer checks the condition, configuration,
and code hashes before resuming. A smoke gate also checks code hashes, so
rerun the smoke test after changing training code. To archive an existing
smoke gate, move its directory out of the default gate path before validating
a new run.

## Publish a final adapter

Run publication explicitly after training. Set `GEMMA_HF_TOKEN` or
`HF_TOKEN` in your shell and use `GEMMA_HF_NAMESPACE` if publishing under a
namespace other than `yobro4619`. Use a token with write access to that
namespace. The publisher requires a completed run at the default output
path, reloads its final adapter, and creates a new **public** Hub repository
named `<namespace>/gemma4_26b_a4b_grpo_<variant>`. It uploads the adapter
and processor and records the Hub revision in `hub_publication.json`.

```bash
.venv/trainer/bin/python publish.py --variant base --check_auth
.venv/trainer/bin/python publish.py --variant base
```
