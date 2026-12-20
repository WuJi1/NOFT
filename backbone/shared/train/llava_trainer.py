import contextlib
import torch
from transformers import Trainer
from transformers.trainer import (
    is_sagemaker_mp_enabled,
    get_parameter_names,
    has_length,
    ALL_LAYERNORM_LAYERS,
    ShardedDDPOption,
    logger,
)
from typing import Optional

from backbone.shared.data import LengthGroupedSampler


class MLLMTrainer(Trainer):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._patch_zero2_no_sync_accumulation()

    def _patch_zero2_no_sync_accumulation(self) -> None:
        """Avoid Accelerate's incompatible ``no_sync`` context for DeepSpeed ZeRO-2.

        Accelerate 0.21 wraps non-boundary micro-batches in ``model.no_sync()``.
        DeepSpeed rejects that context when gradient partitioning is enabled by
        ZeRO stage 2, even though ZeRO-2 itself supports gradient accumulation.
        Keep Accelerate's synchronization bookkeeping, but use a null context so
        DeepSpeed can perform its normal partitioned-gradient reductions.
        """
        accelerator = getattr(self, "accelerator", None)
        state = getattr(accelerator, "state", None)
        plugin = getattr(state, "deepspeed_plugin", None)
        if accelerator is None or plugin is None:
            return

        config = getattr(plugin, "deepspeed_config", None)
        if not isinstance(config, dict):
            return
        zero_config = config.get("zero_optimization", {})
        try:
            zero_stage = int(zero_config.get("stage", 0))
        except (TypeError, ValueError):
            return
        if zero_stage != 2 or int(getattr(self.args, "gradient_accumulation_steps", 1)) <= 1:
            return

        @contextlib.contextmanager
        def _zero2_accumulate(model):
            # This updates accelerator.sync_gradients exactly as the stock
            # implementation does, but avoids calling model.no_sync().
            accelerator._do_sync()
            yield

        accelerator.accumulate = _zero2_accumulate
        logger.info(
            "Patched Accelerate gradient accumulation for DeepSpeed ZeRO-2: "
            "skipping incompatible no_sync() while retaining gradient accumulation."
        )

    def _get_train_sampler(self) -> Optional[torch.utils.data.Sampler]:
        if self.train_dataset is None or not has_length(self.train_dataset):
            return None

        if self.args.group_by_modality_length:
            lengths = self.train_dataset.modality_lengths
            return LengthGroupedSampler(
                batch_size=self.args.train_batch_size,
                world_size=self.args.world_size * self.args.gradient_accumulation_steps,
                lengths=lengths,
                group_by_modality=True,
                generator=self.args.data_seed if self.args.data_seed is not None else None,
            )
        else:
            return super()._get_train_sampler()

    def create_optimizer(self):
        """
        Setup the optimizer with optional separate LR for mm_projector.
        """
        if is_sagemaker_mp_enabled() or self.sharded_ddp == ShardedDDPOption.SIMPLE:
            return super().create_optimizer()

        if self.optimizer is not None:
            return self.optimizer

        opt_model = self.model

        # Params that use weight decay
        decay_parameters = get_parameter_names(opt_model, ALL_LAYERNORM_LAYERS)
        decay_parameters = [name for name in decay_parameters if "bias" not in name]

        # Optional separate LR for mm_projector
        if self.args.mm_projector_lr is not None:
            projector_parameters = [name for name, _ in opt_model.named_parameters() if "mm_projector" in name]
            optimizer_grouped_parameters = [
                # Non-projector (decay)
                {
                    "params": [
                        p for n, p in opt_model.named_parameters()
                        if n in decay_parameters and n not in projector_parameters and p.requires_grad
                    ],
                    "weight_decay": self.args.weight_decay,
                },
                # Non-projector (no decay)
                {
                    "params": [
                        p for n, p in opt_model.named_parameters()
                        if n not in decay_parameters and n not in projector_parameters and p.requires_grad
                    ],
                    "weight_decay": 0.0,
                },
                # Projector (decay) with mm_projector_lr
                {
                    "params": [
                        p for n, p in opt_model.named_parameters()
                        if n in decay_parameters and n in projector_parameters and p.requires_grad
                    ],
                    "weight_decay": self.args.weight_decay,
                    "lr": self.args.mm_projector_lr,
                },
                # Projector (no decay) with mm_projector_lr
                {
                    "params": [
                        p for n, p in opt_model.named_parameters()
                        if n not in decay_parameters and n in projector_parameters and p.requires_grad
                    ],
                    "weight_decay": 0.0,
                    "lr": self.args.mm_projector_lr,
                },
            ]
        else:
            # Standard decay / no-decay groups
            optimizer_grouped_parameters = [
                {
                    "params": [
                        p for n, p in opt_model.named_parameters()
                        if n in decay_parameters and p.requires_grad
                    ],
                    "weight_decay": self.args.weight_decay,
                },
                {
                    "params": [
                        p for n, p in opt_model.named_parameters()
                        if n not in decay_parameters and p.requires_grad
                    ],
                    "weight_decay": 0.0,
                },
            ]

        # The projector group is empty when its parameters are frozen.
        optimizer_grouped_parameters = [
            g for g in optimizer_grouped_parameters if len(g["params"]) > 0
        ]

        optimizer_cls, optimizer_kwargs = Trainer.get_optimizer_cls_and_kwargs(self.args)

        # ShardedDDP path
        if self.sharded_ddp == ShardedDDPOption.SIMPLE:
            from torch.distributed.optim import ZeroRedundancyOptimizer
            self.optimizer = ZeroRedundancyOptimizer(
                params=optimizer_grouped_parameters,
                optimizer_class=optimizer_cls,
                **optimizer_kwargs,
            )
        else:
            self.optimizer = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)
        return self.optimizer


LLaVATrainer = MLLMTrainer
