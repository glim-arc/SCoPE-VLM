# Copyright 2025 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from math_verify import parse, verify
from trl import GRPOConfig, ModelConfig, ScriptArguments, TrlParser, get_peft_config
import torch
import random
import re
from typing import List, Tuple, Optional

random.seed(42)
torch.manual_seed(42)

from transformers import (
    AutoTokenizer,
    AutoProcessor
)

from open_r1.dataset import make_data_module
from vllm import LLM, SamplingParams
from unittest.mock import patch

from open_r1.prompt import scroll_llava_prompt, answer_llava_prompt
from open_r1.rewards import accuracy_reward_scroll, format_reward_scroll
from open_r1.transition_fn import batch_transition_function
from typing import List, Any, Tuple

@dataclass
class GRPOScriptArguments(ScriptArguments):
    """
    Script arguments for the GRPO training script.

    Args:
        reward_funcs (`list[str]`):
            List of reward functions. Possible values: 'accuracy', 'format'.
        grpo_mode (`str`):
            GRPO trainer mode. Possible values: 'last', 'last_two'.
    """
    mode: Optional[str] = field(default="grpo", metadata={"help": "Mode of operation. Possible values: 'sft', 'dpo', 'grpo'."})
    grpo_mode: Optional[str] = field(default="last", metadata={"help": "GRPO trainer mode. Possible values: 'last', 'last_two'."})
    image_folder: Optional[str] = field(default="./")
    data_path: Optional[str] = field(default="./")
    max_step: Optional[int] = field(default=50)
    show_history: Optional[bool] = field(default=False)
    reward_funcs: list[str] = field(
        default_factory=lambda:  ["accuracy", "format"],
        metadata={"help": "List of reward functions. Possible values: 'accuracy', 'format'"},
    )
    transition_funcs: list[str] = field(
        default_factory=lambda: ["CoS"],
        metadata={"help": "List of transition functions in an episode."},
    )
    max_pixels: Optional[int] = field(
        default=12845056,
        metadata={"help": "Maximum number of pixels for the image"},
    )
    min_pixels: Optional[int] = field(
        default=3136,
        metadata={"help": "Minimum number of pixels for the image"},
    )
    load_base_model_from_filesystem: Optional[bool] = field(default=False)
    load_vllm_single_gpu: Optional[bool] = field(default=False)
    use_vllm_client: Optional[bool] = field(default=False)

reward_funcs_registry = {
    "accuracy": accuracy_reward_scroll,
    "format": format_reward_scroll,
}

transition_funcs_registry = {
    "CoS": batch_transition_function
}

def main(script_args, training_args, model_args):
    reward_funcs = [reward_funcs_registry[func] for func in script_args.reward_funcs]
    transition_funcs = [transition_funcs_registry[func] for func in script_args.transition_funcs]

    model_id = model_args.model_name_or_path
    if "Qwen2.5-VL" in model_id or "Qwen2-VL" in model_id or "Aria" in model_id:
        processing_class = AutoProcessor.from_pretrained(model_id,  use_fast=True, model_max_length=training_args.max_prompt_length)
        pad_token_id = processing_class.tokenizer.pad_token_id
        processing_class.pad_token_id = pad_token_id
        processing_class.eos_token_id = processing_class.tokenizer.eos_token_id
        if "Qwen2.5-VL" in model_id or "Qwen2-VL" in model_id:
            processing_class.image_processor.max_pixels = script_args.max_pixels
            processing_class.image_processor.min_pixels = script_args.min_pixels
    else:
        processing_class = AutoTokenizer.from_pretrained(model_id)
        if processing_class.pad_token is None:
            processing_class.pad_token = processing_class.eos_token

    script_args.max_prompt_length = training_args.max_prompt_length
    training_args.load_base_model_from_filesystem = script_args.load_base_model_from_filesystem
    training_args.max_step = script_args.max_step

    assert training_args.per_device_train_batch_size == 1, "Only a batch size of 1 is supported."

    try:
        dataset = make_data_module(processing_class, script_args)
    except Exception as error:
        print("Exception : ", error, "Trying loading in hf.")
        dataset = load_dataset(script_args.dataset_name, name=script_args.dataset_config)

    if model_args.use_peft:
        model_args.lora_target_modules = ["q_proj","v_proj", "lm_head"]

    if script_args.grpo_mode == "last":
        print("Only take the last step for training!")
        from open_r1.trainer.grpo_vllm_server_trainer import Qwen2VLGRPOTrainer
    elif script_args.grpo_mode == "last_two":
        print("Only take the last two steps for training!")
        from open_r1.trainer.grpo_vllm_server_trainer_two import Qwen2VLGRPOTrainer
    else:
        raise NotImplementedError(f"Unknown grpo_mode: {script_args.grpo_mode}. Use 'last' or 'last_two'.")

    trainer_cls = Qwen2VLGRPOTrainer

    trainer = trainer_cls(
        model=model_args.model_name_or_path,
        reward_funcs=reward_funcs,
        trans_funcs=transition_funcs,
        args=training_args,
        train_dataset=dataset[script_args.dataset_train_split],
        eval_dataset=dataset[script_args.dataset_test_split] if training_args.eval_strategy != "no" else None,
        data_collator=dataset["data_collator"],
        processing_class=processing_class,
        peft_config=get_peft_config(model_args),
        attn_implementation=model_args.attn_implementation,
        max_pixels=script_args.max_pixels,
        min_pixels=script_args.min_pixels,
        vllm_server_host=training_args.vllm_server_host,
        vllm_server_port=training_args.vllm_server_port,
        vllm_server_timeout=training_args.vllm_server_timeout,
        )

    import pathlib
    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()

    trainer.save_model(training_args.output_dir)
    if training_args.push_to_hub:
        trainer.push_to_hub(dataset_name=script_args.dataset_name)

if __name__ == "__main__":
    parser = TrlParser((GRPOScriptArguments, GRPOConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()
    main(script_args, training_args, model_args)