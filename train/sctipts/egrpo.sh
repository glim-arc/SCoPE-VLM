#!/bin/bash
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=/SCoPE-VLM/train/src:$PYTHONPATH #Change this

cd ./src

RUN_NAME=SCOPE-VLM-3B-EGRPO

export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="0"

torchrun --nproc_per_node=1 \
     open_r1/grpo_vllm_CoS_step.py \
     --deepspeed ./zero3.json \
     --output_dir model/${RUN_NAME} \
     --model_name_or_path SCOPE-VLM-3B-SFT \
     --dataset_name None \
     --data_path "" \
     --image_folder "" \
     --dataset_train_split train_dataset \
     --dataset_test_split eval_dataset \
     --per_device_train_batch_size 1 \
     --gradient_accumulation_steps 1 \
     --use_peft True \
     --lora_r 128 \
     --lora_alpha 16 \
     --lora_dropout 0.05 \
     --learning_rate 1e-4 \
     --warmup_ratio 0.01 \
     --lr_scheduler_type cosine_with_min_lr \
     --lr_scheduler_kwargs '{"min_lr": 1e-9}' \
     --reward_funcs accuracy format \
     --logging_steps 1 \
     --bf16 \
     --report_to tensorboard \
     --gradient_checkpointing True \
     --attn_implementation flash_attention_2 \
     --max_step 24 \
     --num_iterations 1 \
     --max_pixels  1003520 \
     --max_prompt_length 8096 \
     --max_completion_length 4096 \
     --max_window_len 2 \
     --num_samples_per_group 4 \
     --num_generations 8 \
     --beta 0 \
     --mode grpo \
     --save_total_limit 100 \
     --save_steps 100 \
     --num_train_epochs 1 \
     --run_name $RUN_NAME \
     --use_vllm_client True \
     --vllm_server_host "localhost" \
     --vllm_server_port 7745 \
     --vllm_server_timeout 9999 \
     --is_episodic True
