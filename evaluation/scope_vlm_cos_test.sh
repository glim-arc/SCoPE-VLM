export PYTHONPATH=$PYTHONPATH:/home/sem/SCoPE-VLM
export CUDA_VISIBLE_DEVICES="0,1"
accelerate launch --num_processes=1 --main_process_port=12346 -m lmms_eval \
    --model scope_vlm \
    --model_args="pretrained=Gyubeum/SCOPE-VLM-3B-SFT-Qwen2.5-VL,max_pixels=1003520,use_flash_attention_2=True,max_visit_cnt=2,device_map=auto" \
    --tasks slideVQA_val \
    --batch_size 1 \
    --log_samples \
    --limit 500 \
    --log_samples_suffix scope \
    --output_path /home/sem/SCoPE-VLM/evaluation/outputs/B_SCoPE_slideVQA_val_500.json

#for lora
    # --model_args="pretrained=Gyubeum/SCOPE-VLM-3B-SFT-Qwen2.5-VL,lora=lorar/path,max_pixels=12845056,use_flash_attention_2=True" \
