

import torch
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info
from http import HTTPStatus
from PIL import Image
import os
import sys
import importlib.util

class Qwen2VLLocal:
    def __init__(self, model_path: str, max_pixels: int = 1280*28*28):
        print(f"Initializing local Qwen2-VL model from: {model_path}")
        
        self.processor = AutoProcessor.from_pretrained(
            model_path, 
            trust_remote_code=True,
            max_pixels=max_pixels
        )
        
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,  
            device_map="auto",
            trust_remote_code=True,
            attn_implementation="flash_attention_2"  
        )
        self.model.eval() 
        print("Local Qwen2-VL model loaded successfully.")

    def parse_action_response(self, response_text):
     
        import json
        import re
        try:
           
            parsed = json.loads(response_text)
            
           
            if "action_predict" in parsed:
                return parsed
            
        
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

      
        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            print(f"Error loading image: {e}")
            return (str(e), HTTPStatus.INTERNAL_SERVER_ERROR)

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
            text = self.processor.apply_chat_template(
                messages, 
                tokenize=False, 
                add_generation_prompt=True
            )
            
         
            image_inputs, video_inputs = process_vision_info(messages)
            
            inputs = self.processor(
                text=[text],
                images=image_inputs,
                videos=video_inputs,
                padding=True,
                return_tensors="pt"
            )
            inputs = inputs.to(self.model.device)
            
     
            generated_ids = self.model.generate(
                **inputs,
                max_new_tokens=1024,
                temperature=0.1,  
                do_sample=True,
                top_p=0.9,
                repetition_penalty=1.1,
                pad_token_id=self.processor.tokenizer.eos_token_id
            )
            
            generated_ids_trimmed = [
                out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
            ]
            
            response_text = self.processor.batch_decode(
                generated_ids_trimmed, 
                skip_special_tokens=True, 
                clean_up_tokenization_spaces=False
            )[0].strip()
            
            print(f"[DEBUG] Raw response: {response_text}")
            if not response_text:
                response_text = '{"ACTION": "", "ARGS": {}}'
            return (response_text, HTTPStatus.OK)
            
        except Exception as e:
            print(f"Error during model generation: {e}")
            return (str(e), HTTPStatus.INTERNAL_SERVER_ERROR)


        except Exception as e:
            print(f"Error during model generation: {e}")
            return (str(e), HTTPStatus.INTERNAL_SERVER_ERROR)