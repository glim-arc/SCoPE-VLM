#export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=$PYTHONPATH:/home/sem/SCoPE-VLM
export CUDA_VISIBLE_DEVICES="0,1"
accelerate launch --num_processes=2 --main_process_port=12346 -m lmms_eval \
    --model scope_vlm_cos_serial \
    --model_args="pretrained=Qwen/Qwen2.5-VL-3B-Instruct,max_pixels=12845056,use_flash_attention_2=True" \
    --tasks m3docvqa_val \
    --batch_size 1 \
    --log_samples \
    --log_samples_suffix scope \
    --limit 500 \
    --output_path /home/sem/SCoPE-VLM/evaluation/outputs/qwen_serial_m3docvqa_val.json

#for lora
    # --model_args="pretrained=Gyubeum/SCOPE-VLM-3B-SFT-Qwen2.5-VL,lora=lorar/path,max_pixels=12845056,use_flash_attention_2=True" \
