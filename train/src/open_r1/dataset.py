import os
import copy
from dataclasses import dataclass, field
import json
from typing import Dict, Optional, Sequence, List
from PIL import Image

import time
import random
import yaml
import math
import re
import torch

import transformers
from torch.utils.data import Dataset

class LazyDataset(Dataset):
    def __init__(self, data_path: str, args, processor):
        super(LazyDataset, self).__init__()
        self.processor = processor
        self.data_args = args
        self.list_data_dict = []

        if "{" in data_path and "}" in data_path:
            base_path, file_pattern = re.match(r"^(.*)\{(.*)\}\.json$", data_path).groups()
            file_names = file_pattern.split(",")
            print(f"Loading {file_names} from {base_path}")
            self.data_args.dataset_paths = []
            for file_name in file_names:
                self.data_args.dataset_paths.append(f"{base_path}{file_name}.json")
                full_path = f"{base_path}{file_name}.json"
                print(f"Loading {full_path}")
                with open(full_path, "r") as file:
                    cur_data_dict = json.load(file)
                    print(f"Loaded {len(cur_data_dict)} samples from {full_path}")
                    self.list_data_dict.extend(cur_data_dict)
        elif data_path.endswith(".yaml"):
            with open(data_path, "r") as file:
                yaml_data = yaml.safe_load(file)
                datasets = yaml_data.get("datasets")
                self.data_args.dataset_paths = [dataset.get("json_path") for dataset in datasets]
                for dataset in datasets:
                    json_path = dataset.get("json_path")
                    sampling_strategy = dataset.get("sampling_strategy", "all")
                    sampling_number = None

                    print(f"Loading {json_path} with {sampling_strategy} sampling strategy")

                    if json_path.endswith(".jsonl"):
                        cur_data_dict = []
                        with open(json_path, "r") as json_file:
                            for line in json_file:
                                cur_data_dict.append(json.loads(line.strip()))
                    elif json_path.endswith(".json"):
                        with open(json_path, "r") as json_file:
                            cur_data_dict = json.load(json_file)
                    else:
                        raise ValueError(f"Unsupported file type: {json_path}")

                    if ":" in sampling_strategy:
                        sampling_strategy, sampling_number = sampling_strategy.split(":")
                        if "%" in sampling_number:
                            sampling_number = math.ceil(int(sampling_number.split("%")[0]) * len(cur_data_dict) / 100)
                        else:
                            sampling_number = int(sampling_number)

                    if sampling_strategy == "first" and sampling_number is not None:
                        cur_data_dict = cur_data_dict[:sampling_number]
                    elif sampling_strategy == "end" and sampling_number is not None:
                        cur_data_dict = cur_data_dict[-sampling_number:]
                    elif sampling_strategy == "random" and sampling_number is not None:
                        random.shuffle(cur_data_dict)
                        cur_data_dict = cur_data_dict[:sampling_number]
                        print("randomly shuffled! Sample num: ", sampling_number)

                    print(f"Loaded {len(cur_data_dict)} samples from {json_path}")
                    self.list_data_dict.extend(cur_data_dict)
        else:
            self.data_args.dataset_paths = [data_path]
            print(f"Loading {data_path}")
            with open(data_path, "r") as file:
                cur_data_dict = json.load(file)
                print(f"Loaded {len(cur_data_dict)} samples from {data_path}")
                self.list_data_dict.extend(cur_data_dict)

        random.shuffle(cur_data_dict)
        print(f"Loaded {len(self.list_data_dict)} samples from {data_path}")
        print("Formatting inputs...Skip in lazy mode")

    def __len__(self):
        return len(self.list_data_dict)

    @property
    def lengths(self):
        length_list = []
        for sample in self.list_data_dict:
            img_tokens = 128 if "image" in sample else 0
            
            if "conversations" in sample:
                length_list.append(sum(len(conv["value"].split()) for conv in sample["conversations"]) + img_tokens)
            else:
                length_list.append(1)

        return length_list

    def process_image(self, image_file, overwrite_image_aspect_ratio=None):
        image_folder = self.data_args.image_folder

        try:
            image = Image.open(os.path.join(image_folder, image_file)).convert("RGB")
        except Exception as exn:
            print(f"Failed to open image {image_file}. Exception:", exn)
            raise exn
        
        return image
    
    def llava_to_qwen_multi_turn(self, llava_messages, image):
        qwen_messages = []
        
        if llava_messages[0]["from"] == "user":
            return llava_messages
        
        for index, msg in enumerate(llava_messages):
            sender = msg.get('from', '')
            if sender == 'human':
                new_from = 'user'
            elif sender == 'gpt':
                new_from = 'assistant'
            else:
                new_from = sender

            parts = re.split(r'(<\|Image\|>)', msg.get('value', ''))
            tokens = []
            for part in parts:
                if part == "<image>":
                    tokens.append({"type": "image"})
                elif part and part.strip():
                    tokens.append({"type": "text", "text": part.strip()})
            
            if len(parts) < 2 and sender == 'human' and index == 0:
                tokens = [{"type": "image"} for _ in range(len(image))] + tokens

            qwen_messages.append({
                'role': new_from,
                'content': tokens
            })
        return qwen_messages
    
    def llava_to_qwen_single_turn(self, text, is_user, image):
        if type(text) is list:
            text = text[0]

        new_from = "user" if is_user else "assistant"
        parts = re.split(r'(<\|Image\|>)', text)
        tokens = []
        for part in parts:
            if part == "<image>":
                tokens.append({"type": "image"})
            elif part and part.strip():
                tokens.append({"type": "text", "text": part.strip()})

        if len(tokens) < 2 and is_user:
            tokens = [{"type": "image"} for _ in range(len(image))] + tokens
        
        return [{
            "role": new_from,
            "content": tokens
        }]

    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        num_base_retries = 3

        for attempt_idx in range(num_base_retries):
            try:
                sample = self._get_item(i)
                return sample
            except Exception as e:
                print(f"[Try #{attempt_idx}] Failed to fetch sample {i}. Exception:", e)
                time.sleep(1)

        for attempt_idx in range(num_base_retries):
            try:
                next_index = min(i + 1, len(self.list_data_dict) - 1)
                sample = self._get_item(next_index)
                return sample
            except Exception as e:
                print(f"[Try other #{attempt_idx}] Failed to fetch sample {next_index}. Exception:", e)
                pass

        try:
            sample = self._get_item(i)
            return sample
        except Exception as e:
            raise e

    def _get_item(self, i) -> Dict[str, torch.Tensor]:
        sources = self.list_data_dict[i]
        if isinstance(i, int):
            sources = [sources]
        assert len(sources) == 1, "Don't know why it is wrapped to a list"  # FIXME

        if "images" in sources[0]:
            self.list_data_dict[i]["image"] = self.list_data_dict[i]["images"]

        if "image" in sources[0]:
            image_file = self.list_data_dict[i]["image"]
            if type(image_file) is list:
                image = [self.process_image(f) for f in image_file]
            else:
                image = [self.process_image(image_file)]
        else:
            sources = copy.deepcopy([e["conversations"] for e in sources])

        data_dict = {}

        if "image" in self.list_data_dict[i]:
            data_dict["image"] = image

        if "conversations" in self.list_data_dict[i]:
            data_dict["messages"] = self.llava_to_qwen_multi_turn(self.list_data_dict[i].get("conversations", i), image)

        if "messages" in self.list_data_dict[i]:
            data_dict["messages"] = self.llava_to_qwen_multi_turn(self.list_data_dict[i].get("messages", i), image)
        
        if "prompt" in self.list_data_dict[i]:
            data_dict["prompt"] = self.list_data_dict[i].get("prompt", i)
            data_dict["prompt_conv"] = self.llava_to_qwen_single_turn(self.list_data_dict[i].get("prompt", i), True, image)

        if "completion" in self.list_data_dict[i]:
            data_dict["completion"] = self.list_data_dict[i].get("completion", i)

            if "solution" not in self.list_data_dict[i]:
                data_dict["solution"] = data_dict["completion"]
                
            data_dict["completion"] = self.llava_to_qwen_single_turn(self.list_data_dict[i].get("completion", i), False, None)

        if "chosen" in self.list_data_dict[i]:
            data_dict["chosen"] = self.list_data_dict[i].get("chosen", i)
            data_dict["chosen_conv"] = self.llava_to_qwen_single_turn(self.list_data_dict[i].get("chosen", i), False, None)
        
        if "rejected" in self.list_data_dict[i]:
            data_dict["rejected"] = self.list_data_dict[i].get("rejected", i)
            data_dict["rejected_conv"] = self.llava_to_qwen_single_turn(self.list_data_dict[i].get("rejected", i), False, None)

        if "problem" in self.list_data_dict[i]:
            data_dict["problem"] = self.list_data_dict[i].get("problem", i)
            data_dict["prompt_conv"] = self.llava_to_qwen_single_turn(self.list_data_dict[i].get("problem", i), True, image)

        if "solution" in self.list_data_dict[i]:
            data_dict["solution"] =  self.list_data_dict[i].get("solution", i)
            data_dict["completion"] = self.llava_to_qwen_single_turn(self.list_data_dict[i].get("solution", i), False, None)
        
        if "id" in self.list_data_dict[i]:
            data_dict["id"] = self.list_data_dict[i].get("id", i)
        else:
            data_dict["id"] = i
        
        return data_dict

    def map(self, map_fn, **map_kwargs):
        """
        Apply a transformation function to every sample in the dataset.

        Args:
            map_fn (callable): A function that accepts a sample (dictionary) and additional keyword arguments,
                            and returns a transformed sample.
            **map_kwargs: Additional keyword arguments to pass to map_fn.

        Returns:
            LazyDataset: The dataset instance with its underlying data transformed.
        """
        writer_batch_size = map_kwargs.pop("writer_batch_size", None)
        fn_kwargs = map_kwargs.pop("fn_kwargs", None)

        if fn_kwargs is not None:
            new_list = []
            for i in range(0, len(self.list_data_dict), writer_batch_size):
                batch = self.list_data_dict[i: i + writer_batch_size]
                new_batch = [map_fn(sample, **fn_kwargs) for sample in batch]
                new_list.extend(new_batch)
            self.list_data_dict = new_list
        elif writer_batch_size is not None:
            new_list = []
            for i in range(0, len(self.list_data_dict), writer_batch_size):
                batch = self.list_data_dict[i: i + writer_batch_size]
                new_batch = [map_fn(sample, **map_kwargs) for sample in batch]
                new_list.extend(new_batch)
            self.list_data_dict = new_list
        else:
            self.list_data_dict = [map_fn(sample, **map_kwargs) for sample in self.list_data_dict]

        return self

@dataclass
class CustomDataCollator(object):
    """Collate examples for fine-tuning."""

    processor: transformers.AutoProcessor
    mode: str
    args: object

    def process_label(self, labels):
        labels[labels == self.processor.tokenizer.pad_token_id] = -100
        image_tokens = [151652, 151653, 151655]
        for image_token_id in image_tokens:
            labels[labels == image_token_id] = -100
        return labels

    def __call__(self, instances: Sequence[Dict]):
        instances_batch = {key: [instance[key] for instance in instances] for key in instances[0].keys()}

        if self.mode == "sft":
            texts = [
                self.processor.apply_chat_template(example["messages"], tokenize=False) for example in instances
            ]

            batch = self.processor(text=texts, images=instances_batch["image"], return_tensors="pt", padding=True,truncation=True, padding_side="left")

            batch["input_ids"] = batch["input_ids"][:, :self.args.max_length]
            batch["attention_mask"] = batch["attention_mask"][:, :self.args.max_length]

            labels = batch["input_ids"].clone()
            batch["labels"] = self.process_label(labels)

        elif self.mode == "dpo":
            batch = {}
            for key in ["prompt", "chosen", "rejected"]:

                texts = [ self.processor.apply_chat_template(example[key + "_conv"], tokenize=False) for example in instances ]

                batch.update(self.processor(
                    text=texts, images=instances_batch["image"], return_tensors="pt", padding=True,truncation=True, padding_side="left"
                ))

                if key == "prompt":
                    max_length = self.args.max_prompt_length
                else:
                    max_length = self.args.max_completion_length 

                batch[key + "_input_ids"] = batch["input_ids"][:, -max_length:]
                batch[key + "_attention_mask"] = batch["attention_mask"][:, -max_length:]
        elif self.mode == "grpo":
            QUESTION_TEMPLATE = "{Question} Output the thinking process in <think> </think> and final answer in <answer> </answer> tags."

            batch = instances
            for index, example in enumerate(batch):
                prompt = example['prompt_conv'][-1]["content"][-1]["text"][:self.args.max_prompt_length]
                if "<think>" in prompt and "<answer>" in "prompt":
                    example['prompt_conv'][-1]["content"][-1]["text"]=prompt
                else:
                    example['prompt_conv'][-1]["content"][-1]["text"]=QUESTION_TEMPLATE.format(Question=prompt)

                if "problem" not in batch[index] and "prompt" in batch[index]:
                    batch[index]["problem"] = prompt

                if "solution" not in batch[index] and "completion" in batch[index]:
                    batch[index]["solution"] = batch[index]["completion"][:self.args.max_prompt_length]

                batch[index]["prompt"] = example['prompt_conv'][:self.args.max_prompt_length]
        else:
            batch = instances_batch

        return batch

def make_data_module(processor: transformers.AutoProcessor, args) -> Dict:
    """Make dataset and collator for supervised fine-tuning."""
    train_dataset = LazyDataset(processor=processor, data_path=args.data_path, args=args)
    data_collator = CustomDataCollator(processor=processor, mode=args.mode, args=args)
    return dict(train_dataset=train_dataset, eval_dataset=None, data_collator=data_collator)