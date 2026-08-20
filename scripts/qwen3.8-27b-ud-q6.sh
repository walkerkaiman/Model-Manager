#!/usr/bin/env bash

export CUDA_VISIBLE_DEVICES="0,1"
/home/linuxbrew/.linuxbrew/bin/llama \
  serve \
  -hf unsloth/Qwen3.8-27B-GGUF:Q6_K_XL \
  --host 127.0.0.1 \
  --port 8080 \
  --no-kv-offload \
  --ctx-size 262144 \
  --flash-attn on \
  --repeat-penalty 1.1 \
  --temp 1.0 \
  --tensor-split 1,1 \
  --top-k 20 \
  --top-p 0.95
