#!/usr/bin/env bash
MODEL="Qwen/Qwen2.5-VL-3B-Instruct"

HOST="0.0.0.0"
PORT=7745

export CUDA_VISIBLE_DEVICES="1"

echo "Starting vLLM API server for ${MODEL} at ${HOST}:${PORT}..."
trl vllm-serve \
    --model "${MODEL}" \
    --host "${HOST}" \
    --port "${PORT}" \
    --dtype "auto" \
    --max_model_len 4096 \
    --gpu_memory_utilization 0.90 \
    --enable-prefix-caching True