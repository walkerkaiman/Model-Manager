#!/usr/bin/env bash

export CUDA_VISIBLE_DEVICES="0"
/home/linuxbrew/.linuxbrew/bin/llama \
  serve \
  -hf chimingw/Qwen3.8-27B-Uncensored-OrcaRouter-GGUF:Q4_K_M \
  --host 127.0.0.1 \
  --port 8080 \
  --kv-offload \
  --ctx-size 32768 \
  --flash-attn on \
  --repeat-penalty 1.1 \
  --temp 1.0 \
  --top-k 20 \
  --top-p 0.95
