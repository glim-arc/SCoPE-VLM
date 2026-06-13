export PYTHONPATH=$PYTHONPATH:/home/sem/SCoPE-VLM
export CUDA_VISIBLE_DEVICES="0,1"
accelerate launch --num_processes=1 --main_process_port=12346 -m lmms_eval \
    --model scope_vlm_cos_serial \
    --model_args="pretrained=Gyubeum/SCOPE-VLM-3B-SFT-Qwen2.5-VL,max_pixels=1003520,use_flash_attention_2=True,device_map=auto,max_visit_cnt=1" \
    --tasks slideVQA_val \
    --batch_size 1 \
    --limit 500 \
    --log_samples \
    --log_samples_suffix scope \
    --output_path /home/sem/SCoPE-VLM/evaluation/outputs/B_SCoPE_serial_slideVQA_val_500.json


#for lora
    # --model_args="pretrained=Gyubeum/SCOPE-VLM-3B-SFT-Qwen2.5-VL,lora=lorar/path,max_pixels=12845056,use_flash_attention_2=True" \
