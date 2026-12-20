# Modified for the NOFT distribution based on Prism.
# Copyright 2023-present the HuggingFace Inc. team.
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

"""NOFT training wrapper retaining Prism's module names for covariance lookup."""
from typing import Any

import torch.nn as nn

from .tuners import OFTNullConfig, OFTNullModel


class PeftModel(nn.Module):
    def __init__(self, model: nn.Module, peft_config: OFTNullConfig, adapter_name: str = "default"):
        super().__init__()
        self.config = getattr(model, "config", {"model_type": "custom"})
        self.active_adapter = adapter_name
        self.peft_type = peft_config.peft_type
        self.peft_config = {adapter_name: peft_config}
        self.base_model = OFTNullModel(model, self.peft_config, adapter_name)
        if getattr(model, "is_gradient_checkpointing", True):
            self._prepare_model_for_gradient_checkpointing(model)

    @property
    def active_peft_config(self):
        return self.peft_config[self.active_adapter]

    def get_base_model(self):
        return self.base_model.model

    def _prepare_model_for_gradient_checkpointing(self, model: nn.Module):
        r"""
        Prepares the model for gradient checkpointing if necessary
        """
        if not (getattr(model, "is_loaded_in_8bit", False) or getattr(model, "is_loaded_in_4bit", False)):
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
            elif hasattr(model, "get_input_embeddings"):

                def make_inputs_require_grad(module, input, output):
                    output.requires_grad_(True)

                model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)
        return model

    def print_trainable_parameters(self):
        """
        Prints the number of trainable parameters in the model.
        """
        try:
            from utils.rank import is_local_main_process

            if not is_local_main_process():
                return
        except ImportError:
            pass
        trainable_params = 0
        all_param = 0
        for _, param in self.named_parameters():
            num_params = param.numel()
            # if using DS Zero 3 and the weights are initialized empty
            if num_params == 0 and hasattr(param, "ds_numel"):
                num_params = param.ds_numel

            all_param += num_params
            if param.requires_grad:
                trainable_params += num_params
        print(
            f"trainable params: {trainable_params:,d} || all params: {all_param:,d} || trainable%: {100 * trainable_params / all_param}"
        )

    def __getattr__(self, name: str):
        """Forward missing attributes to the wrapped module."""
        try:
            return super().__getattr__(name)  # defer to nn.Module's logic
        except AttributeError:
            return getattr(self.base_model, name)

    def forward(self, *args: Any, **kwargs: Any):
        """
        Forward pass of the model.
        """
        return self.get_base_model()(*args, **kwargs)


class PeftModelForCausalLM(PeftModel):
    """Forward multimodal arguments to the underlying causal language model."""

    def forward(
        self, input_ids=None, attention_mask=None, inputs_embeds=None, labels=None,
        output_attentions=None, output_hidden_states=None, return_dict=None, **kwargs,
    ):
        return self.base_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            inputs_embeds=inputs_embeds,
            labels=labels,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            **kwargs,
        )


def get_peft_model(model: nn.Module, peft_config: OFTNullConfig, adapter_name="default") -> PeftModel:
    peft_config.base_model_name_or_path = model.__dict__.get("name_or_path")
    wrapper = PeftModelForCausalLM if peft_config.task_type == "CAUSAL_LM" else PeftModel
    return wrapper(model, peft_config, adapter_name)
