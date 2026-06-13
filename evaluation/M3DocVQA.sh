export PYTHONPATH=$PYTHONPATH:/path/to/cloned/folder
export CUDA_VISIBLE_DEVICES="[YOUR_GPU_INDICES]"
accelerate launch --num_processes=1 --main_process_port=12346 -m lmms_eval \
    --model scope_vlm \
    --model_args="pretrained=Gyubeum/SCOPE-VLM-3B-SFT-Qwen2.5-VL,max_pixels=2007040,use_flash_attention_2=True,device_map=auto,max_visit_count=2" \
    --tasks m3docvqa_val \
    --batch_size 1 \
    --log_samples \
    --log_samples_suffix scope \
    --output_path ./results/M3DocVQA.jsonl


#for lora
    # --model_args="pretrained=Gyubeum/SCOPE-VLM-3B-SFT-Qwen2.5-VL,lora_path=lora/path,max_pixels=12845056,use_flash_attention_2=True,max_visit_count=2" \

#2560 image token by step for qwen multi image
    #--model qwen2_5_vl \
    #--model_args="pretrained=Qwen/Qwen2.5-VL-3B-Instruct,max_pixels=2007040,use_flash_attention_2=True,device_map=auto" \
    #--log_samples_suffix multi_images \

#2560 image token by step for qwen SCoPE
    #--model scope_vlm \
    #--model_args="pretrained=Qwen/Qwen2.5-VL-3B-Instruct,max_pixels=2007040,use_flash_attention_2=True,device_map=auto,max_visit_count=2" \

#1280 image token by step for qwen multi image
    #--model qwen2_5_vl \
    #--model_args="pretrained=Qwen/Qwen2.5-VL-3B-Instruct,max_pixels=1003520,use_flash_attention_2=True,device_map=auto,devide_mode_on=True" \
    #--log_samples_suffix multi_images \

#1280 image token per image for SCoPE-vlm
    #--model scope_vlm \
    #--model_args="pretrained=Gyubeum/SCOPE-VLM-3B-SFT-Qwen2.5-VL,max_pixels=1003520,use_flash_attention_2=True,device_map=auto,max_visit_count=2" \
 
#1280 image token by step for qwen SCoPE
    #--model scope_vlm \
    #--model_args="pretrained=Qwen/Qwen2.5-VL-3B-Instruct,max_pixels=1003520,use_flash_attention_2=True,device_map=auto,devide_mode_on=True,max_visit_count=2" \

#for table 5 test : CoS method / visit 1 time
    #--model_args="pretrained=Gyubeum/SCOPE-VLM-3B-SFT-Qwen2.5-VL,max_pixels=1003520,use_flash_attention_2=True,device_map=auto,max_visit_count=1" \
    #--output_path ./results/M3DocVQA_500_subset.jsonl

#for table 5 test : Serial method / visit 1 time
    #--model scope_vlm_cos_serial \
    #--model_args="pretrained=Gyubeum/SCOPE-VLM-3B-SFT-Qwen2.5-VL,max_pixels=1003520,use_flash_attention_2=True,device_map=auto,max_visit_count=1" \
    #--log_samples_suffix Serial \
    #--output_path ./results/M3DocVQA_500_subset.jsonl

#for table 5 test : Random method / visit 1 time
    #--model scope_vlm_cos_random \
    #--model_args="pretrained=Gyubeum/SCOPE-VLM-3B-SFT-Qwen2.5-VL,max_pixels=1003520,use_flash_attention_2=True,device_map=auto,max_visit_count=1" \
    #--log_samples_suffix Random \
    #--output_path ./results/M3DocVQA_500_subset.jsonl