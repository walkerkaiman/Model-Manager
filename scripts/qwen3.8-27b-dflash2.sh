#!/usr/bin/env bash

export CUDA_VISIBLE_DEVICES="0,1"
/home/kaiman/Documents/Llama.cpp/llama.cpp/build/bin/llama-server \
  -hf bartowski/Qwen3.8-27B-GGUF:Q5_K_L \
  --host 127.0.0.1 \
  --port 8080 \
  --spec-type draft-dflash \
  --spec-draft-n-max 7 \
  --spec-draft-hf incoai/Qwen3.8-27B-DFlash2-GGUF:Q4_K_M \
  --no-kv-offload \
  --ctx-size 32768 \
  --flash-attn on \
  --repeat-penalty 1.1 \
  --temp 1.0 \
  --tensor-split 1,1 \
  --top-k 20 \
  --top-p 0.95
