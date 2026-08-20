#!/usr/bin/env bash

export CUDA_VISIBLE_DEVICES="0"
/home/linuxbrew/.linuxbrew/bin/llama \
  serve \
  -hf xtuner/llava-llama-3-8b-v1_1-gguf:F16 \
  --host 127.0.0.1 \
  --port 8080 \
  --kv-offload \
  --ctx-size 32768 \
  --flash-attn on \
  --gpu-layers 999 \
  --repeat-penalty 1.1 \
  --temp 1.0 \
  --top-k 20 \
  --top-p 0.95
