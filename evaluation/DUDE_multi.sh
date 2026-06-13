#!/usr/bin/env bash
export CUDA_VISIBLE_DEVICES="0,1"

accelerate launch \
  --num_processes=2 \
  --main_process_port=12346 \
  --gpu_ids="0,1" \
  -m lmms_eval \
  --model qwen2_5_vl \
  --model_args="pretrained=Qwen/Qwen2.5-VL-3B-Instruct,\
max_pixels=12845056,\
use_flash_attention_2=True" \
  --tasks DUDE_val \
  --batch_size 1 \
  --limit 10 \
  --output_path /home/sem/SCoPE-VLM/evaluation/outputs/Qwen2_5_VL_DUDE_val.json

