"""Transformers 4.57 Trainer adapter used only by the Qwen3-VL backbone."""

from __future__ import annotations

import contextlib
from typing import Optional

import torch
from transformers import Trainer
from transformers.pytorch_utils import ALL_LAYERNORM_LAYERS
from transformers.trainer import (
    get_parameter_names,
    has_length,
    is_sagemaker_mp_enabled,
    logger,
)

from backbone.shared.data import LengthGroupedSampler


class Qwen3VLTrainer(Trainer):
    """PRISM CL hooks and optimizer grouping on the Transformers 4.57 API."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._patch_zero2_no_sync_accumulation()

    def _patch_zero2_no_sync_accumulation(self) -> None:
        accelerator = getattr(self, "accelerator", None)
        state = getattr(accelerator, "state", None)
        plugin = getattr(state, "deepspeed_plugin", None)
        config = getattr(plugin, "deepspeed_config", None)
        if accelerator is None or not isinstance(config, dict):
            return
        try:
            zero_stage = int(config.get("zero_optimization", {}).get("stage", 0))
        except (TypeError, ValueError):
            return
        if zero_stage != 2 or int(getattr(self.args, "gradient_accumulation_steps", 1)) <= 1:
            return

        @contextlib.contextmanager
        def _zero2_accumulate(model):
            accelerator._do_sync()
            yield

        accelerator.accumulate = _zero2_accumulate
        logger.info(
            "Patched Accelerate gradient accumulation for DeepSpeed ZeRO-2: "
            "skipping incompatible no_sync()."
        )

    def _get_train_sampler(
        self, train_dataset: Optional[torch.utils.data.Dataset] = None
    ) -> Optional[torch.utils.data.Sampler]:
        dataset = self.train_dataset if train_dataset is None else train_dataset
        if dataset is None or not has_length(dataset):
            return None
        if self.args.group_by_modality_length:
            return LengthGroupedSampler(
                batch_size=self.args.train_batch_size,
                world_size=self.args.world_size * self.args.gradient_accumulation_steps,
                lengths=dataset.modality_lengths,
                group_by_modality=True,
                generator=None,
            )
        return super()._get_train_sampler(train_dataset)

    def create_optimizer(self):
        if is_sagemaker_mp_enabled():
            return super().create_optimizer()
        if self.optimizer is not None:
            return self.optimizer

        opt_model = self.model
        decay_parameters = get_parameter_names(opt_model, ALL_LAYERNORM_LAYERS)
        decay_parameters = [name for name in decay_parameters if "bias" not in name]
        projector_parameters = {
            name for name, _ in opt_model.named_parameters() if "mm_projector" in name
        }

        groups = []
        projector_lr = getattr(self.args, "mm_projector_lr", None)
        for use_decay, is_projector in (
            (True, False),
            (False, False),
            (True, True),
            (False, True),
        ):
            if is_projector and projector_lr is None:
                continue
            params = [
                parameter
                for name, parameter in opt_model.named_parameters()
                if parameter.requires_grad
                and (name in decay_parameters) == use_decay
                and (name in projector_parameters) == is_projector
            ]
            if not params:
                continue
            group = {
                "params": params,
                "weight_decay": self.args.weight_decay if use_decay else 0.0,
            }
            if is_projector:
                group["lr"] = projector_lr
            groups.append(group)

        optimizer_cls, optimizer_kwargs = Trainer.get_optimizer_cls_and_kwargs(
            self.args, model=opt_model
        )
        self.optimizer = optimizer_cls(groups, **optimizer_kwargs)
        return self.optimizer
