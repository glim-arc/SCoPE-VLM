import torch
from transformers import AutoProcessor
from qwen_vl_utils import process_vision_info
from http import HTTPStatus
from PIL import Image
import os
import sys
import importlib.util
from vllm import LLM, SamplingParams
from typing import Dict, Optional, List

class Qwen2VLLocal:
    def __init__(self, model_path: str, max_pixels: int = 1280*28*28, device_num: int = 0):
        print(f"Initializing local Qwen2-VL model with VLLM from: {model_path}")
        
        self.processor = AutoProcessor.from_pretrained(
            model_path, 
            trust_remote_code=True,
            max_pixels=max_pixels
        )

        self.model = LLM(
            model=model_path,
            gpu_memory_utilization=0.90,
            max_model_len=8096,
            enable_prefix_caching=True,
            device=f"cuda:{device_num}",
            trust_remote_code=True,
            dtype="bfloat16"
        )
        
        print("Local Qwen2-VL model with VLLM loaded successfully.")

    def parse_action_response(self, response_text):
        import json
        import re
        try:
            # Try to parse as JSON first
            parsed = json.loads(response_text)
            
            # If already in expected format
            if "action_predict" in parsed:
                return parsed
            
            # If in simplified format
            if "ACTION" in parsed:
                return {
                    "action_predict": {
                        "COAT": {
                            "tag": {
                                "ACTION": parsed.get("ACTION", ""),
                                "ARGS": parsed.get("ARGS", {}),
                                "THINK": parsed.get("THINK", ""),
                                "NEXT": parsed.get("NEXT", "")
                            }
                        }
                    }
                }
            
            # Fallback to regex parsing
            action_match = re.search(r'"ACTION":\s*"([^"]*)"', response_text)
            args_match = re.search(r'"ARGS":\s*({[^}]*})', response_text)
            think_match = re.search(r'"THINK":\s*"([^"]*)"', response_text)
            next_match = re.search(r'"NEXT":\s*"([^"]*)"', response_text)
            
            action = action_match.group(1) if action_match else ""
            args = {}
            if args_match:
                try:
                    args = json.loads(args_match.group(1))
                except:
                    bbox_match = re.search(r'"bbox":\s*\[([^\]]*)\]', response_text)
                    if bbox_match:
                        try:
                            bbox_values = [int(x.strip()) for x in bbox_match.group(1).split(',')]
                            args = {"bbox": bbox_values}
                        except:
                            pass
            
            think = think_match.group(1) if think_match else ""
            next_action = next_match.group(1) if next_match else ""
            
            return {
                "action_predict": {
                    "COAT": {
                        "tag": {
                            "ACTION": action,
                            "ARGS": args,
                            "THINK": think,
                            "NEXT": next_action
                        }
                    }
                }
            }
            
        except Exception as e:
            print(f"[DEBUG] JSON parsing failed: {e}")
            return {
                "action_predict": {
                    "COAT": {
                        "tag": {
                            "ACTION": "",
                            "ARGS": {}
                        }
                    }
                }
            }

    def get_response(self, image_paths, prompt_list, **kwargs):
        if isinstance(image_paths, list):
            image_path = image_paths[0]
        else:
            image_path = image_paths

        instruction_text = prompt_list[0][1] if prompt_list else "Describe the image."
        
        print(f"[DEBUG] Processing image: {image_path}")
        print(f"[DEBUG] Instruction: {instruction_text}")

        # Load image
        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image: {e}")
            return (str(e), HTTPStatus.INTERNAL_SERVER_ERROR)

        # Prepare messages
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image, "max_pixels": 1004270}, 
                    {"type": "text", "text": instruction_text}
                ]
            }
        ]
        
        try:
            # Apply chat template
            text = self.processor.apply_chat_template(
                messages, 
                tokenize=False, 
                add_generation_prompt=True
            )
            
            # Prepare input for VLLM
            input_data = {
                "prompt": text,
                "multi_modal_data": {"image": image},
            }
            

            sampling_params = SamplingParams(
                temperature=0.1,
                top_p=0.9,
                top_k=50,
                max_tokens=1024,
                repetition_penalty=1.1,
                skip_special_tokens=True
            )
            

            print("In")

            outputs = self.model.generate([input_data], sampling_params)
            
            response_text = outputs[0].outputs[0].text.strip()
            
            print(f"[DEBUG] Raw response: {response_text}")
            if not response_text:
                response_text = '{"ACTION": "", "ARGS": {}}'
            return (response_text, HTTPStatus.OK)
            
        except Exception as e:
            print(f"Error during model generation: {e}")
            return (str(e), HTTPStatus.INTERNAL_SERVER_ERROR)