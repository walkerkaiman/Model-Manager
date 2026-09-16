#!/usr/bin/env bash
# qwen3.8-flash-next — unsloth/Qwen3.8-Flash-Next-GGUF UD-IQ4_XS (~70 GiB MoE, 125B-class)
# Launch recipe (basic v1):
#   - both 3090s: --tensor-split 1,1 with --split-mode layer = weights split evenly.
#   - mmap is ON by default and nothing pins the whole model to VRAM, so layers that
#     don't fit in free VRAM stay memory-mapped from disk / page through RAM — spill as needed.
#   - --kv-offload (GPU-first): KV fills remaining VRAM on both cards first, spills to RAM when full.
set -euo pipefail

export CUDA_VISIBLE_DEVICES="0,1"

# NOTE: the UD-IQ4_XS files live in a subfolder of the repo, so "-hf ... :UD-IQ4_XS"
# cannot resolve them — name shard 1 with -hff; llama.cpp auto-downloads all shards.
/home/linuxbrew/.linuxbrew/bin/llama-server \
  -hf unsloth/Qwen3.8-Flash-Next-GGUF \
  -hff "UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf" \
  --host 127.0.0.1 \
  --port 8080 \
  --kv-offload \
  -ngl 99 \
  --split-mode layer \
  --tensor-split 1,1 \
  -c 131072 \
  -fa on \
  -ctk q8_0 \
  -ctv q8_0 \
  --reasoning on \
  --no-reasoning-preserve \
  # coding task mode (mirrors the Qwen 3.8 profile; no reasoning caps)
  --temp 0.7 \
  --top-p 0.8 \
  --top-k 20 \
  --min-p 0.0 \
  --presence-penalty 1.5 \
  --repeat-penalty 1.1
