from __future__ import annotations

import copy
import json
import math
import os
import textwrap
from collections import defaultdict
from this import d
from typing import Any, Callable, Optional, Union
from unittest.mock import patch

import deepspeed
import torch
import torch.utils.data
import transformers
from accelerate.utils import (
    broadcast,
    broadcast_object_list,
    gather_object,
)
from datasets import Dataset, IterableDataset
from packaging import version
from torch import nn
from transformers import (
    AriaForConditionalGeneration,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoProcessor,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
    Qwen2VLForConditionalGeneration,
    Qwen2_5_VLForConditionalGeneration,
    Trainer,
    TrainerCallback,
)

from transformers.utils import is_peft_available
from transformers.integrations.deepspeed import is_deepspeed_zero3_enabled

from vllm_client import VLLMClient
from trl.extras.profiling import profiling_context

from trl.data_utils import (
    apply_chat_template,
    is_conversational,
    maybe_apply_chat_template,
)
from trl.models import create_reference_model, prepare_deepspeed
from trl.trainer.grpo_config import GRPOConfig
from trl.trainer.utils import (
    generate_model_card,
    get_comet_experiment_url,
    pad,
    peft_module_casting_to_bf16,
)

if is_peft_available():
    from peft import (
        PeftConfig,
        PeftModel,
        get_peft_model,
        get_peft_model_state_dict,
        set_peft_model_state_dict,
    )

from vllm import LLM, SamplingParams

RewardFunc = Union[str, PreTrainedModel, Callable[[list, list], list[float]]]
TransFunc = Union[str, PreTrainedModel, Callable[[list, list], list[float]]]


def set_requires_grad(parameters, requires_grad: bool):
    for p in parameters:
        p.requires_grad = requires_grad


def nanstd(tensor: torch.Tensor) -> torch.Tensor:
    """Var/std that ignores NaNs (1?D tensors only)."""
    var = torch.nanmean((tensor - torch.nanmean(tensor, keepdim=True)) ** 2)
    cnt = torch.sum(~torch.isnan(tensor))
    var = var * cnt / (cnt - 1)
    return torch.sqrt(var)

class Qwen2VLGRPOTrainer(Trainer):
    _tag_names = ["trl", "grpo"]

    def __init__(
        self,
        model: Union[str, PreTrainedModel],
        reward_funcs: Union[RewardFunc, list[RewardFunc]],
        trans_funcs: Union[TransFunc, list[TransFunc]],
        args: GRPOConfig | None = None,
        train_dataset: Optional[Union[Dataset, IterableDataset]] = None,
        eval_dataset: Optional[
            Union[Dataset, IterableDataset, dict[str, Union[Dataset, IterableDataset]]]
        ] = None,
        data_collator: Optional[Callable] = None,
        processing_class: Optional[PreTrainedTokenizerBase] = None,
        reward_processing_classes: Optional[
            Union[PreTrainedTokenizerBase, list[PreTrainedTokenizerBase]]
        ] = None,
        callbacks: Optional[list[TrainerCallback]] = None,
        optimizers: tuple[
            Optional[torch.optim.Optimizer], Optional[torch.optim.lr_scheduler.LambdaLR]
        ] = (None, None),
        peft_config: Optional["PeftConfig"] = None,

        max_pixels: int | None = 12_845_056,
        min_pixels: int | None = 3_136,
        attn_implementation: str = "flash_attention_2",

        vllm_server_host: str = "127.0.0.1",
        vllm_server_port: int = 8000,
        vllm_server_timeout: int = 60,
        guided_decoding_regex: str | None = None,
    ):

        if args is None:
            model_name = model if isinstance(model, str) else model.config._name_or_path
            args = GRPOConfig(f"{model_name.split('/')[-1]}-GRPO")
        self.args = args

        model_init_kwargs = args.model_init_kwargs or {}
        model_init_kwargs["attn_implementation"] = attn_implementation

        if isinstance(model, str):
            model_id = model
            torch_dtype = model_init_kwargs.get("torch_dtype", "auto")
            if args.bf16:
                torch_dtype = torch.bfloat16
            model_init_kwargs["torch_dtype"] = torch_dtype
            model_init_kwargs["use_cache"] = False if args.gradient_checkpointing else True

            if "Qwen2-VL" in model_id:
                model = Qwen2VLForConditionalGeneration.from_pretrained(
                    model_id, **model_init_kwargs
                )
            elif "Qwen2.5-VL" in model_id:
                model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    model_id, **model_init_kwargs
                )
            elif "Aria" in model_id:
                model_init_kwargs.pop("use_cache", None)
                model = AriaForConditionalGeneration.from_pretrained(
                    model_id, **model_init_kwargs
                )
            else:
                model = AutoModelForCausalLM.from_pretrained(model_id, **model_init_kwargs)
        else:
            model_id = model.config._name_or_path
            if args.model_init_kwargs is not None:
                raise ValueError(
                    "You passed `model_init_kwargs` but `model` is already instantiated."
                )

        if peft_config is not None:
            if is_peft_available():
                if is_deepspeed_zero3_enabled():
                    with deepspeed.zero.Init():
                        model = get_peft_model(model, peft_config)
                else:
                    model = get_peft_model(model, peft_config)
            else:
                raise ImportError("PEFT not available but `peft_config` given.")

        if peft_config is None:
            print("Loading reference model")
            if is_deepspeed_zero3_enabled():
                if "Qwen2-VL" in model_id:
                    self.ref_model = Qwen2VLForConditionalGeneration.from_pretrained(model_id, **model_init_kwargs)
                elif "Qwen2.5-VL" in model_id:
                    self.ref_model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_id, **model_init_kwargs)
                elif "Aria" in model_id:
                    self.ref_model = AriaForConditionalGeneration.from_pretrained(model_id, **model_init_kwargs)
                else:
                    self.ref_model = AutoModelForCausalLM.from_pretrained(model_id, **model_init_kwargs)
            else:
                self.ref_model = create_reference_model(model)
        else:
            self.ref_model = None

        if processing_class is None:
            if "Qwen" in model_id or "Aria" in model_id:
                processing_class = AutoProcessor.from_pretrained(model_id)
                processing_class.pad_token_id = processing_class.tokenizer.pad_token_id
                processing_class.eos_token_id = processing_class.tokenizer.eos_token_id
                if "Qwen" in model_id:
                    processing_class.image_processor.max_pixels = max_pixels
                    processing_class.image_processor.min_pixels = min_pixels
            else:
                processing_class = AutoTokenizer.from_pretrained(
                    model.config._name_or_path, padding_side="left"
                )
        self.processing_class = processing_class

        reward_funcs = (
            reward_funcs if isinstance(reward_funcs, list) else [reward_funcs]
        )
        for i, rf in enumerate(reward_funcs):
            if isinstance(rf, str):
                reward_funcs[i] = AutoModelForSequenceClassification.from_pretrained(
                    rf, num_labels=1, **model_init_kwargs
                )
        self.reward_funcs = reward_funcs
        self.trans_func = trans_funcs[0]

        if reward_processing_classes is None:
            reward_processing_classes = [None] * len(reward_funcs)
        elif not isinstance(reward_processing_classes, list):
            reward_processing_classes = [reward_processing_classes]
        elif len(reward_processing_classes) != len(reward_funcs):
            raise ValueError(
                "Mismatch between reward tokenizers & reward functions length."
            )

        for i, (rproc, rfunc) in enumerate(
            zip(reward_processing_classes, reward_funcs)
        ):
            if isinstance(rfunc, PreTrainedModel):
                if rproc is None:
                    rproc = AutoTokenizer.from_pretrained(rfunc.config._name_or_path)
                if rproc.pad_token_id is None:
                    rproc.pad_token = rproc.eos_token
                rfunc.config.pad_token_id = rproc.pad_token_id
                reward_processing_classes[i] = rproc
        self.reward_processing_classes = reward_processing_classes

        if data_collator is None:
            def data_collator(features):
                return features
        self.data_collator = data_collator

        self.max_prompt_length = args.max_prompt_length
        self.max_completion_length = args.max_completion_length
        self.num_generations = args.num_generations
        self.beta = args.beta
        self.epsilon = 0.2
        self.epsilon_high = self.epsilon

        self._metrics = defaultdict(list)

        super().__init__(
            model=model,
            args=args,
            data_collator=data_collator,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processing_class,
            callbacks=callbacks,
            optimizers=optimizers,
        )


        self.model_accepts_loss_kwargs = False

        if self.ref_model is not None:
            if self.is_deepspeed_enabled:
                self.ref_model = prepare_deepspeed(self.ref_model, self.accelerator)
            else:
                self.ref_model = self.accelerator.prepare_model(
                    self.ref_model, evaluation_mode=True
                )

        for i, rf in enumerate(self.reward_funcs):
            if isinstance(rf, PreTrainedModel):
                self.reward_funcs[i] = self.accelerator.prepare_model(
                    rf, evaluation_mode=True
                )

        self.sampling_params = SamplingParams(
                    temperature=0.9,
                    top_p=0.9,
                    top_k=50,
                    max_tokens=self.max_completion_length,
                )
        
        if self.accelerator.is_main_process:
            self.vllm_client = VLLMClient(
                host=vllm_server_host,
                server_port=vllm_server_port,
                connection_timeout=vllm_server_timeout,
            )
            self.vllm_client.init_communicator()
        else:
            self.vllm_client = None

        self.guided_decoding_regex = guided_decoding_regex
        self._last_loaded_step = -1

        self.accelerator.wait_for_everyone()

    def _move_model_to_vllm(self):
        """Push current (possibly LoRA?merged) weights to the vLLM server."""
        deepspeed_plugin = self.accelerator.state.deepspeed_plugin
        zero3 = deepspeed_plugin is not None and deepspeed_plugin.zero_stage == 3
        gather_ctx = deepspeed.zero.GatheredParameters if zero3 else torch.no_grad

        if is_peft_available() and isinstance(self.model, PeftModel):
            with gather_ctx(list(self.model.parameters())):
                self.model.merge_adapter()
                for n, p in self.model.named_parameters():
                    name = (
                        n.removeprefix("base_model.model.")
                        .replace(".base_layer", "")
                        .replace("modules_to_save.default.", "")
                    )
                    if self.model.prefix in name or "original_module" in name:
                        continue
                    if self.accelerator.is_main_process:
                        self.vllm_client.update_named_param(name, p.data)
                self.model.unmerge_adapter()
        else:
            for name, param in self.model.named_parameters():
                with gather_ctx([param]):
                    if self.accelerator.is_main_process:
                        self.vllm_client.update_named_param(name, param.data)

        if self.accelerator.is_main_process:
            self.vllm_client.reset_prefix_cache()


    def _set_signature_columns_if_needed(self):
        if self._signature_columns is None:
            self._signature_columns = ["prompt"]

    def _prepare_inputs(self, inputs):
        return inputs

    def _generate_batch(
        self,
        cur_prompts: list[str],
        image_inputs: list[Any],
    ):
        device = self.accelerator.device

        prompts_text = []
        for prompt in cur_prompts:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            text = self.processing_class.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            prompts_text.append(text)

        batch_image_inputs = [[img] for img in image_inputs]

        inputs_vllm = []
        for ptxt, img_data in zip(prompts_text, batch_image_inputs):
            payload = {"prompt": ptxt}
            if img_data is not None:
                payload["multi_modal_data"] = {"image": img_data}
                if hasattr(self.processing_class, "image_processor"):
                    payload["mm_processor_kwargs"] = {
                        "max_pixels": self.processing_class.image_processor.max_pixels,
                        "min_pixels": self.processing_class.image_processor.min_pixels,
                    }
            inputs_vllm.append(payload)

        all_inputs_vllm = gather_object(inputs_vllm)
        if self.accelerator.is_main_process:
            with profiling_context(self, "vLLM.generate"):
                outputs = self.vllm_client.generate(
                    inputs_vllm=all_inputs_vllm,
                    sampling_params=self.sampling_params,
                    repetition_penalty=1.0,
                    guided_decoding_regex=self.guided_decoding_regex,
                )
        else:
            outputs = [None] * len(all_inputs_vllm)

        completion_ids_all = broadcast_object_list(outputs, from_process=0)
        slice_idx = slice(
            self.accelerator.process_index * len(prompts_text),
            (self.accelerator.process_index + 1) * len(prompts_text),
        )
        completion_ids_local = completion_ids_all[slice_idx]

        raw_completion_ids = [list(ids) for ids in completion_ids_local]
        completion_tensors = [
            torch.tensor(ids, device=device, dtype=torch.long)
            for ids in completion_ids_local
        ]
        completion_ids = pad(
            completion_tensors, padding_value=self.processing_class.pad_token_id
        )
        completions = self.processing_class.batch_decode(
            completion_ids, skip_special_tokens=True
        )

        prompt_inputs = self.processing_class(
            text=prompts_text,
            images=batch_image_inputs,
            return_tensors="pt",
            padding=True,
            padding_side="left",
            add_special_tokens=False,
        )
        prompt_inputs = super()._prepare_inputs(prompt_inputs)

        if self.max_prompt_length is not None:
            prompt_inputs["input_ids"] = prompt_inputs["input_ids"][
                :, -self.max_prompt_length :
            ]
            prompt_inputs["attention_mask"] = prompt_inputs["attention_mask"][
                :, -self.max_prompt_length :
            ]

        return (
            completion_ids,
            raw_completion_ids,
            completions,
            prompt_inputs,
            prompts_text,
            batch_image_inputs,
        )

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        if return_outputs:
            raise ValueError("GRPOTrainer does not support returning outputs.")

        device = self.accelerator.device

        if self.state.global_step != self._last_loaded_step:
            self._move_model_to_vllm()
            self._last_loaded_step = self.state.global_step

        prompts = [x["prompt"] for x in inputs]
        images = [x["image"] for x in inputs]
        if isinstance(images[0], list):
            images = images[0]

        question = [x["problem"] for x in inputs]
        if isinstance(question, list):
            question = question[0]
            if isinstance(question, list):
                question = question[0]

        rollout_generations = 1
        completions = ["<scroll>+0</scroll>\n<note></note>"] * rollout_generations
        visited_map = [[False] * len(images) for _ in range(rollout_generations)]
        page_trajectory = [[] for _ in range(rollout_generations)]
        note_history = ["" for _ in range(rollout_generations)]

        max_step = min(len(images), self.args.max_step)

        (
            cur_prompts,
            image_inputs,
            note_history,
            visited_map,
            page_trajectory,
            is_episode_over,
            is_valid_scroll_list,
        ) = self.trans_func(
            completions,
            question,
            images,
            visited_map,
            page_trajectory,
            note_history,
        )

        final_step_state: dict[str, Any] | None = None
        previous_step_state: dict[str, Any] | None = None

        for step_idx in range(max_step):
            (
                completion_ids,
                raw_completion_ids,
                completions,
                prompt_inputs,
                prompts_text,
                batch_image_inputs,
            ) = self._generate_batch(cur_prompts, image_inputs)

            (
                next_cur_prompts,
                next_image_inputs,
                note_history,
                visited_map,
                page_trajectory,
                is_episode_over,
                is_valid_scroll_list,
            ) = self.trans_func(
                completions,
                question,
                images,
                visited_map,
                page_trajectory,
                note_history,
            )

            top_idx = 0
            top_prompt = copy.deepcopy(cur_prompts[top_idx])
            top_image_input = image_inputs[top_idx]
            top_page_trajectory = copy.deepcopy(page_trajectory[top_idx])
            top_is_valid_scroll = is_valid_scroll_list[top_idx]
            top_completion_tokens = copy.deepcopy(raw_completion_ids[top_idx])
            top_completion_text = completions[top_idx]

            if is_episode_over[top_idx] or step_idx == max_step - 1:
                final_step_state = {
                    "prompt": top_prompt,
                    "image_input": top_image_input,
                    "page_trajectory": top_page_trajectory,
                    "is_valid_scroll": top_is_valid_scroll,
                    "completion_tokens": top_completion_tokens,
                    "completion_text": top_completion_text,
                }
                break

            previous_step_state = {
                "prompt": top_prompt,
                "image_input": top_image_input,
                "page_trajectory": top_page_trajectory,
                "is_valid_scroll": top_is_valid_scroll,
                "completion_tokens": top_completion_tokens,
                "completion_text": top_completion_text,
            }

            cur_prompts = [copy.deepcopy(next_cur_prompts[top_idx]) for _ in range(rollout_generations)]
            visited_map = [copy.deepcopy(visited_map[top_idx]) for _ in range(rollout_generations)]
            page_trajectory = [copy.deepcopy(page_trajectory[top_idx]) for _ in range(rollout_generations)]
            note_history = [copy.deepcopy(note_history[top_idx]) for _ in range(rollout_generations)]
            image_inputs = [next_image_inputs[top_idx] for _ in range(rollout_generations)]
            is_episode_over = [is_episode_over[top_idx] for _ in range(rollout_generations)]
            is_valid_scroll_list = [is_valid_scroll_list[top_idx] for _ in range(rollout_generations)]

        if final_step_state is None:
            raise RuntimeError("Episode did not reach a terminal state within max_step")

        cur_prompts = [copy.deepcopy(final_step_state["prompt"]) for _ in range(self.num_generations)]
        image_inputs = [final_step_state["image_input"] for _ in range(self.num_generations)]

        (
            _,
            raw_completion_ids,
            completions,
            prompt_inputs,
            _,
            _,
        ) = self._generate_batch(cur_prompts, image_inputs)

        raw_completion_ids[0] = copy.deepcopy(final_step_state["completion_tokens"])
        completions[0] = final_step_state["completion_text"]

        completion_tensors = [
            torch.tensor(token_list, device=device, dtype=torch.long)
            for token_list in raw_completion_ids
        ]
        completion_ids = pad(
            completion_tensors, padding_value=self.processing_class.pad_token_id
        )

        page_trajectory = [
            copy.deepcopy(final_step_state["page_trajectory"]) for _ in range(self.num_generations)
        ]
        is_valid_scroll_list = [
            final_step_state["is_valid_scroll"] for _ in range(self.num_generations)
        ]

        (
            _,
            _,
            _,
            advantages,
        ) = self.process_rewards(
            completion_ids,
            completions,
            prompt_inputs,
            model,
            inputs,
            cur_prompts,
            device,
            page_trajectory,
            is_valid_scroll_list,
            max_page_len=max_step,
        )

        last_step_loss = self.single_step_loss(
            completion_ids,
            completions,
            prompt_inputs,
            model,
            inputs,
            cur_prompts,
            device,
            page_trajectory,
            is_valid_scroll_list,
            advantages,
            max_page_len=max_step,
        )

        if step_idx > 1:
            cur_prompts = [copy.deepcopy(previous_step_state["prompt"]) for _ in range(self.num_generations)]
            image_inputs = [previous_step_state["image_input"] for _ in range(self.num_generations)]

            (
                _,
                raw_completion_ids,
                completions,
                prompt_inputs,
                _,
                _,
            ) = self._generate_batch(cur_prompts, image_inputs)

            raw_completion_ids[0] = copy.deepcopy(previous_step_state["completion_tokens"])
            completions[0] = previous_step_state["completion_text"]

            completion_tensors = [
                torch.tensor(token_list, device=device, dtype=torch.long)
                for token_list in raw_completion_ids
            ]
            completion_ids = pad(
                completion_tensors, padding_value=self.processing_class.pad_token_id
            )

            page_trajectory = [
                copy.deepcopy(previous_step_state["page_trajectory"]) for _ in range(self.num_generations)
            ]
            is_valid_scroll_list = [
                previous_step_state["is_valid_scroll"] for _ in range(self.num_generations)
            ]

            (
                _,
                _,
                _,
                advantages,
            ) = self.process_rewards(
                completion_ids,
                completions,
                prompt_inputs,
                model,
                inputs,
                cur_prompts,
                device,
                page_trajectory,
                is_valid_scroll_list,
                max_page_len=max_step,
            )

            second_last_step_loss = self.single_step_loss(
                completion_ids,
                completions,
                prompt_inputs,
                model,
                inputs,
                cur_prompts,
                device,
                page_trajectory,
                is_valid_scroll_list,
                advantages,
                max_page_len=max_step,
            )
        else:
            second_last_step_loss = last_step_loss

        self._metrics["last_step_loss"].append(
            self.accelerator.gather_for_metrics(last_step_loss).item()
        )
        self._metrics["second_last_step_loss"].append(
            self.accelerator.gather_for_metrics(second_last_step_loss).item()
        )

        loss = (last_step_loss + second_last_step_loss) / 2

        return loss
    
    def process_rewards(self, completion_ids, completions, batched_inputs, model, inputs, cleaned_cur_prompts, device, page_trajectory, is_valid_scroll_list, max_page_len):
        num_generations = len(page_trajectory)

        is_eos = completion_ids == self.processing_class.eos_token_id
        eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=device)
        eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
        sequence_indices = torch.arange(is_eos.size(1), device=device).expand(is_eos.size(0), -1)
        completion_mask = (sequence_indices <= eos_idx.unsqueeze(1)).int()

        if is_conversational(inputs[0]):
            completions = [[{"role": "assistant", "content": completion}] for completion in completions]

        prompts = cleaned_cur_prompts

        rewards_per_func = torch.zeros(len(prompts), len(self.reward_funcs), device=device)
        for i, (reward_func, reward_processing_class) in enumerate(
                zip(self.reward_funcs, self.reward_processing_classes)
        ):
            if isinstance(reward_func, PreTrainedModel):
                if is_conversational(inputs[0]):
                    messages = [{"messages": p + c} for p, c in zip(prompts, completions)]
                    texts = [apply_chat_template(x, reward_processing_class)["text"] for x in messages]
                else:
                    texts = [p + c for p, c in zip(prompts, completions)]
                reward_inputs = reward_processing_class(
                    texts, return_tensors="pt", padding=True, padding_side="right", add_special_tokens=False
                )
                reward_inputs = super()._prepare_inputs(reward_inputs)

                with torch.no_grad():
                    rewards_per_func[:, i] = reward_func(**reward_inputs).logits[:, 0]  # Shape (B*G,)
            else:
                reward_kwargs = {key: [] for key in inputs[0].keys() if key not in ["prompt", "completion"]}
                for key in reward_kwargs:
                    for example in inputs:
                        reward_kwargs[key].extend([example[key]] * num_generations)
                
                reward_kwargs["page_trajectory"] = page_trajectory
                reward_kwargs["is_valid_scroll_list"] = is_valid_scroll_list
                reward_kwargs["max_page_len"] = max_page_len
                reward_kwargs["processing_class"] = self.processing_class

                output_reward_func = reward_func(prompts=prompts, completions=completions, **reward_kwargs)
                rewards_per_func[:, i] = torch.tensor(output_reward_func, dtype=torch.float32, device=device)

        rewards = rewards_per_func.sum(dim=1)

        mean_grouped_rewards = rewards.view(-1, self.num_generations).mean(dim=1)
        std_grouped_rewards = torch.stack([nanstd(reward_group) for reward_group in rewards.view(-1, self.num_generations)])

        mean_grouped_rewards = mean_grouped_rewards.repeat_interleave(num_generations, dim=0)
        std_grouped_rewards = std_grouped_rewards.repeat_interleave(num_generations, dim=0)
        advantages = (rewards - mean_grouped_rewards) / (std_grouped_rewards + 1e-4)

        accuracy_idx = None
        for j, reward_func in enumerate(self.reward_funcs):
            if isinstance(reward_func, PreTrainedModel):
                func_name = reward_func.config._name_or_path.split("/")[-1]
            else:
                func_name = reward_func.__name__
            if "accuracy_reward_scroll" in func_name:
                accuracy_idx = j
                break

        if accuracy_idx is None:
            raise ValueError("accuracy_reward_scroll not found in self.reward_funcs")
        
        accuracy_rewards = rewards_per_func[:, accuracy_idx]
        # GRPO selection: pick the best candidate to continue the trajectory
        selected_index = torch.argmax(accuracy_rewards.detach()).item()

        # GRPO grouping: use the full group; no subsampling
        sampled_group_indices = torch.arange(num_generations, device=device)

        reward_per_func = self.accelerator.gather_for_metrics(rewards_per_func[sampled_group_indices]).mean(0)

        for i, reward_func in enumerate(self.reward_funcs):
            if isinstance(reward_func, PreTrainedModel):
                reward_func_name = reward_func.config._name_or_path.split("/")[-1]
            else:
                reward_func_name = reward_func.__name__
            self._metrics[f"rewards/{reward_func_name}"].append(reward_per_func[i].item())

        self._metrics["reward"].append(self.accelerator.gather_for_metrics(rewards).mean().item())

        self._metrics["reward_std"].append(self.accelerator.gather_for_metrics(std_grouped_rewards).mean().item())
        
        return selected_index, sampled_group_indices, rewards, advantages
    
    def single_step_loss(self, completion_ids, completions, batched_inputs, model, inputs, cleaned_cur_prompts, device, page_trajectory, is_valid_scroll_list, advantages, max_page_len):
        num_generations = len(page_trajectory)
        prompt_completion_ids = torch.cat([batched_inputs["input_ids"], completion_ids], dim=1)

        is_eos = completion_ids == self.processing_class.eos_token_id
        eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=device)
        eos_idx[is_eos.any(dim=1)] = is_eos.int().argmax(dim=1)[is_eos.any(dim=1)]
        sequence_indices = torch.arange(is_eos.size(1), device=device).expand(is_eos.size(0), -1)
        completion_mask = (sequence_indices <= eos_idx.unsqueeze(1)).int()

        attention_mask = torch.cat([batched_inputs["attention_mask"], completion_mask], dim=1)

        def get_per_token_logps(model, **inputs):
            logits = model(**inputs).logits  # (B, L, V)
            logits = logits[:, :-1, :]  # (B, L-1, V), exclude the last logit: it corresponds to the next token pred
            input_ids = inputs['input_ids'][:,1:]  # (B, L-1), exclude the first input ID since we don't have logits for it
            per_token_logps = []
            for logits_row, input_ids_row in zip(logits, input_ids):
                log_probs = logits_row.log_softmax(dim=-1)
                token_log_prob = torch.gather(log_probs, dim=1, index=input_ids_row.unsqueeze(1)).squeeze(1)
                per_token_logps.append(token_log_prob)
            return torch.stack(per_token_logps)

        batched_inputs1 = batched_inputs.copy()


        batched_inputs1["input_ids"] = prompt_completion_ids
        batched_inputs1["attention_mask"] = attention_mask
        
        per_token_logps = get_per_token_logps(model, **batched_inputs1)

        with torch.no_grad():
            if self.ref_model is not None:
                ref_per_token_logps = get_per_token_logps(self.ref_model, **batched_inputs1)
            else:
                unwrapped_model = self.accelerator.unwrap_model(model)
                with unwrapped_model.disable_adapter():
                    ref_per_token_logps = get_per_token_logps(unwrapped_model.base_model, **batched_inputs1)

        prompt_length = batched_inputs["input_ids"].size(1)
        per_token_logps = per_token_logps[:, prompt_length - 1:]
        ref_per_token_logps = ref_per_token_logps[:, prompt_length - 1:].detach()

        per_token_kl = torch.exp(ref_per_token_logps - per_token_logps) - (ref_per_token_logps - per_token_logps) - 1

        if is_conversational(inputs[0]):
            completions = [[{"role": "assistant", "content": completion}] for completion in completions]

        coef_1 = torch.exp(per_token_logps - ref_per_token_logps.detach())
        coef_2 = torch.clamp(coef_1, 1 - self.epsilon, 1 + self.epsilon_high)
        per_token_loss1 = coef_1 * advantages.unsqueeze(1)
        per_token_loss2 = coef_2 * advantages.unsqueeze(1)
        per_token_loss = torch.min(per_token_loss1, per_token_loss2)

        per_token_loss = -(per_token_loss - self.beta * per_token_kl)
        loss = ((per_token_loss * completion_mask).sum(dim=1) / completion_mask.sum(dim=1)).mean()

        completion_length = self.accelerator.gather_for_metrics(completion_mask.sum(1)).float().mean().item()
        self._metrics["completion_length"].append(completion_length)

        if self.beta != 0:
            mean_kl = ((per_token_kl * completion_mask).sum(dim=1) / completion_mask.sum(dim=1)).mean()
            self._metrics["kl"].append(self.accelerator.gather_for_metrics(mean_kl).mean().item())

        return loss

    def log(self, logs: dict[str, float], start_time: Optional[float] = None) -> None:
        metrics = {key: sum(val) / len(val) for key, val in self._metrics.items()}  # average the metrics
        logs = {**logs, **metrics}
        if version.parse(transformers.__version__) >= version.parse("4.47.0.dev0"):
            super().log(logs, start_time)
        else:
            super().log(logs)
        self._metrics.clear()

    def create_model_card(
            self,
            model_name: Optional[str] = None,
            dataset_name: Optional[str] = None,
            tags: Union[str, list[str], None] = None,
    ):
        """
        Creates a draft of a model card using the information available to the `Trainer`.

        Args:
            model_name (`str` or `None`, *optional*, defaults to `None`):
                Name of the model.
            dataset_name (`str` or `None`, *optional*, defaults to `None`):
                Name of the dataset used for training.
            tags (`str`, `list[str]` or `None`, *optional*, defaults to `None`):
                Tags to be associated with the model card.
        """
        if not self.is_world_process_zero():
            return

        if hasattr(self.model.config, "_name_or_path") and not os.path.isdir(self.model.config._name_or_path):
            base_model = self.model.config._name_or_path
        else:
            base_model = None

        tags = tags or []
        if isinstance(tags, str):
            tags = [tags]

        if hasattr(self.model.config, "unsloth_version"):
            tags.append("unsloth")

        model_card = generate_model_card(
            base_model=base_model,
            model_name=model_name,
            hub_model_id=self.hub_model_id,
            dataset_name=dataset_name,
            tags=tags,
            wandb_url=None,
            comet_url=get_comet_experiment_url(),
            trainer_name="GRPO",
        )

        model_card.save(os.path.join(self.args.output_dir, "README.md"))
