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


from trl import (
    ModelConfig,
    ScriptArguments,
    SFTConfig,
    TrlParser,
    get_kbit_device_map,
    get_peft_config,
    get_quantization_config,
)

from transformers import (
    AutoTokenizer,
    AutoProcessor
)

from typing import Optional
from dataclasses import dataclass, field

from open_r1.trainer.sft_trainer import SFTTrainer
from open_r1.dataset import make_data_module

import random
import torch

random.seed(42)
torch.manual_seed(42)

@dataclass
class SFTScriptArguments(ScriptArguments):
    """
    Script arguments for the GRPO training script.

    Args:
        reward_funcs (`list[str]`):
            List of reward functions. Possible values: 'accuracy', 'format'.
    """
    mode: Optional[str] = field(default="sft", metadata={"help": "Mode of operation. Possible values: 'sft', 'dpo', 'grpo'."})

    image_folder: Optional[str] = field(default="./")

    data_path: Optional[str] = field(default="./")

    max_pixels: Optional[int] = field(
        default=5000,
        metadata={"help": "Maximum number of pixels for the image"},
    )
    min_pixels: Optional[int] = field(
        default=3136,
        metadata={"help": "Minimum number of pixels for the image"},
    )

def main(script_args, training_args, model_args):
    ################
    # Model init kwargs & Tokenizer
    ################
    quantization_config = get_quantization_config(model_args)
    model_kwargs = dict(
        revision=model_args.model_revision,
        trust_remote_code=model_args.trust_remote_code,
        attn_implementation=model_args.attn_implementation,
        torch_dtype=model_args.torch_dtype,
        use_cache=False if training_args.gradient_checkpointing else True,
        device_map=get_kbit_device_map() if quantization_config is not None else None,
        quantization_config=quantization_config,
    )
    training_args.model_init_kwargs = model_kwargs

    model_id = model_args.model_name_or_path
    if "Qwen2.5-VL" in model_id or "Qwen2-VL" in model_id or "Aria" in model_id:
        processing_class = AutoProcessor.from_pretrained(model_id,  use_fast=True, model_max_length=training_args.max_length)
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

    ################
    # Dataset
    ################
    # HF dataset
    #dataset = load_dataset(script_args.dataset_name, name=script_args.dataset_config)
    
    script_args.max_length = training_args.max_length
    training_args.max_pixels = script_args.max_pixels
    training_args.min_pixels = script_args.min_pixels

    dataset = make_data_module(processing_class, script_args)

    if model_args.use_peft:
        model_args.lora_target_modules = ["q_proj","v_proj", "lm_head"]

    training_args.dataset_kwargs={"skip_prepare_dataset": True}
    ################
    # Training
    ################
    trainer = SFTTrainer(
        model=model_args.model_name_or_path,
        args=training_args,
        train_dataset=dataset[script_args.dataset_train_split],
        eval_dataset=dataset[script_args.dataset_test_split] if training_args.eval_strategy != "no" else None,
        data_collator=dataset["data_collator"],
        processing_class=processing_class,
        peft_config=get_peft_config(model_args),
    )

    import pathlib
    if list(pathlib.Path(training_args.output_dir).glob("checkpoint-*")):
        trainer.train(resume_from_checkpoint=True)
    else:
        trainer.train()

    # Save and push to hub
    trainer.save_model(training_args.output_dir)
    if training_args.push_to_hub:
        trainer.push_to_hub(dataset_name=script_args.dataset_name)


if __name__ == "__main__":
    parser = TrlParser((SFTScriptArguments, SFTConfig, ModelConfig))
    script_args, training_args, model_args = parser.parse_args_and_config()
    main(script_args, training_args, model_args)
