#!/bin/bash

GPU_NUM=8
export OMP_NUM_THREADS=${GPU_NUM}


export NCCL_BLOCKING_WAIT=0
export TOKENIZERS_PARALLELISM=false
DASK_DISTRIBUTED__DIAGNOSTICS__NVML=False

export HF_HOME=""

cd SCoPE-VLM/train/src
OUTPUT_DIR=SCOPE-VLM-3B-SFT

torchrun --nproc_per_node=${GPU_NUM} \
 open_r1/sft.py \
    --deepspeed ./zero3.json \
    --output_dir model/${OUTPUT_DIR} \
    --model_name_or_path  Qwen/Qwen2.5-VL-3B-Instruct \
    --dataset_name None \
    --data_path ./sft.yaml \
    --dataset_train_split train_dataset \
    --dataset_test_split eval_dataset \
    --image_folder /workspace/data/SCoPE \
    --remove_unused_columns False \
    --max_length 8192 \
    --max_pixels 1003520 \
    --mode sft \
    --learning_rate=2e-5 \
    --warmup_ratio 0.03 \
    --use_peft False\
    --per_device_train_batch_size 2 \
    --gradient_accumulation_steps 4 \
    --logging_steps 1 \
    --bf16 True \
    --gradient_checkpointing True \
    --attn_implementation flash_attention_2 \
    --save_total_limit 3 \
    --report_to tensorboard \
    --save_steps 500 \
    --num_train_epochs 1