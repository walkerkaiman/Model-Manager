#!/usr/bin/env bash
# qwen3.8-flash-next — unsloth/Qwen3.8-Flash-Next-GGUF UD-IQ4_XS (~89 GiB MoE, 125B-class)
# Launch recipe (v2, mirrors config/profiles/qwen3.8-flash-next.yaml):
#   - qwen4exp build REQUIRED: Flash-Next needs the qwen4exp arch (upstream c6824a9+);
#     the brew + /home/kaiman/Documents/Llama.cpp builds don't know it.
#   - both 3090s: CUDA_VISIBLE_DEVICES=0,1.
#   - -ngl auto: lets --fit place every layer that fits across both cards and spill the
#     rest to RAM/mmap (a pinned -ngl 99 defeats fit → 31 GB buffer on a 24 GB card → OOM).
#   - UD-IQ4_XS shards live in a repo SUBFOLDER → -hf bare repo + -hff first shard
#     (shards 2-3 download automatically). "repo:UD-IQ4_XS" tag form 404s.
#   - --kv-offload (GPU-first): KV fills remaining VRAM on both cards first, spills to RAM.
set -euo pipefail

export CUDA_VISIBLE_DEVICES="0,1"

/home/kaiman/Documents/llama.cpp-qwen4exp/llama-server \
  -hf unsloth/Qwen3.8-Flash-Next-GGUF \
  -hff "UD-IQ4_XS/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf" \
  --host 127.0.0.1 \
  --port 8080 \
  --kv-offload \
  -ngl auto \
  -c 131072 \
  -fa on \
  -ctk q8_0 \
  -ctv q8_0 \
  --reasoning on \
  --no-reasoning-preserve \
  --temp 0.7 \
  --top-p 0.8 \
  --top-k 20 \
  --min-p 0.0 \
  --presence-penalty 1.5 \
  --repeat-penalty 1.1
