from __future__ import annotations

import os
import logging
import math
import re
import gc
import time
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Dict, List, Optional

if TYPE_CHECKING:
    import torch.nn as nn

import torch
from safetensors.torch import load_file, save_file

from backbone.shared.peft_llm_targets import collect_peft_target_linear_suffixes
from config.backbone.constants import IMAGE_TOKEN_INDEX
from config.methods import oftnull
from method.base.context import CLContext
from method.base.integration import CLIntegration
from method.custom.oftnull.gradient_grouping import (
    cayley_skew_gradient,
    gradient_guided_partition,
    partition_score,
)


class OftnullIntegration(CLIntegration):
    _MODALITIES = ("visual", "text")
    defer_train_end_finalization = True

    def __init__(self, config: Any):
        super().__init__(config)
        self._cov_inputs: Dict[str, Dict[str, torch.Tensor]] = {
            modality: {} for modality in self._MODALITIES
        }
        self._cov_counts: Dict[str, Dict[str, torch.Tensor]] = {
            modality: {} for modality in self._MODALITIES
        }
        self._hook_handles: List[Any] = []
        self._cov_module_specs: List[tuple[str, int]] = []
        self._covariance_aliases: Dict[str, str] = {}
        self._cov_synced = False
        self._force_covariance_capture = False
        self._post_train_covariance_recomputed = False
        self._final_merge_complete = False
        self._gradient_permutation_prepared = False
        self._modality_masks: Dict[str, Optional[torch.Tensor]] = {
            modality: None for modality in self._MODALITIES
        }

    def initialize_model(self, model: nn.Module) -> None:
        for _, p in model.named_parameters():
            p.requires_grad = False
        self._setup_oftnull(model)
        if self._skip_covariance_update_for_task():
            if self._is_rank0():
                print(
                    "OFT-Null final task: skipping covariance hooks and cumulative covariance update.",
                    flush=True,
                )
        else:
            self._register_covariance_hooks(model)

    def _find_target_modules(self, model: nn.Module) -> List[str]:
        return collect_peft_target_linear_suffixes(model, self.config)

    def _skip_covariance_update_for_task(self, task_id: Optional[int] = None) -> bool:
        current = int(
            getattr(self.config, "cur_task", 0)
            if task_id is None
            else task_id
        )

        if not bool(getattr(self.config, "skip_last_task_covariance_update", False)):
            return False
        task_count = int(getattr(self.config, "task_num", 0) or 0)
        return task_count > 0 and current == task_count - 1

    @staticmethod
    def _task0_sibling_path(checkpoint_dir: str) -> str:
        checkpoint_dir = os.path.expanduser(str(checkpoint_dir or "").strip()).rstrip(os.sep)
        if not checkpoint_dir:
            return ""
        parent = os.path.dirname(checkpoint_dir)
        name = os.path.basename(checkpoint_dir)
        match = re.match(r"^(Task)(\d+)(_.+)$", name)
        if match is None:
            return checkpoint_dir
        prefix, _, suffix = match.groups()
        return os.path.join(parent, f"{prefix}0{suffix}")

    def _cumulative_covariance_path(self, checkpoint_dir: Optional[str] = None) -> str:
        """Resolve the single cumulative covariance directory.

        NOFT keeps merged weights per task, but visual/text covariances are
        cumulative. Store and read those large states from Task0's checkpoint
        directory to avoid writing them into every subsequent task checkpoint.
        """
        raw = str(checkpoint_dir or getattr(self.config, "previous_task_model_path", "") or "")
        if not raw:
            return ""
        return self._task0_sibling_path(raw)

    def _previous_task_covariance_path(self) -> str:
        return self._cumulative_covariance_path()

    def _covariance_save_path(self, output_dir: str) -> str:
        if not bool(getattr(self.config, "keep_only_latest_covariance", False)):
            return output_dir
        cur_task = int(getattr(self.config, "cur_task", 0) or 0)
        if cur_task <= 0:
            return output_dir
        prev = self._previous_task_covariance_path()
        return prev or output_dir

    def _setup_oftnull(self, model: nn.Module) -> None:
        from PEFT import OFTNullConfig, get_peft_model

        target_modules = self._find_target_modules(model)
        print(
            "OFT-Null config: "
            f"r={int(getattr(self.config, 'oft_r', 32))} "
            f"null_thres={float(getattr(self.config, 'null_thres', 0.2))} "
            f"null_space_device={str(getattr(self.config, 'null_space_device', 'cuda'))} "
            f"max_null_space_dim={int(getattr(self.config, 'max_null_space_dim', 0))} "
            f"covariance_dtype={str(getattr(self.config, 'covariance_dtype', 'fp32'))}",
            flush=True,
        )
        peft_config = OFTNullConfig(
            r=int(getattr(self.config, "oft_r", 32)),
            oft_null_block_size=int(getattr(self.config, "oft_null_block_size", 0)),
            module_dropout=float(getattr(self.config, "module_dropout", 0.05)),
            target_modules=target_modules,
            bias="none",
            task_type="CAUSAL_LM",
            task_index=int(getattr(self.config, "cur_task", 0)),
            null_space_path=self._previous_task_covariance_path(),
            null_thres=float(getattr(self.config, "null_thres", 0.2)),
            null_space_device=str(getattr(self.config, "null_space_device", "cuda")),
            max_null_space_dim=int(getattr(self.config, "max_null_space_dim", 0)),
            # Start in natural order. Each task installs its permutation once.
            poet_random_permutation=False,
            coft_null=bool(getattr(self.config, "coft_null", False)),
            eps=float(getattr(self.config, "oft_eps", 6e-5)),
            block_share=bool(getattr(self.config, "block_share", False)),
            init_weights=bool(getattr(self.config, "init_oft_weights", True)),
            exclude_module_path_segments=self.peft_exclude_module_path_segments,
        )

        base_model = getattr(model, "_base_model", None)
        if base_model is not None:
            peft_model = get_peft_model(base_model, peft_config)
            object.__setattr__(model, "_base_model", peft_model)
            if hasattr(model, "_modules"):
                model._modules["_base_model"] = peft_model
        else:
            get_peft_model(model, peft_config)

        released_bytes = self._release_historical_covariance_sources(peft_config)
        if released_bytes > 0:
            gc.collect()
            if self._is_rank0():
                print(
                    "OFT-Null released historical covariance source tensors after "
                    f"null-space construction: {released_bytes / (1024 ** 3):.2f} GiB per rank.",
                    flush=True,
                )

        peft_wrapped = getattr(model, "_base_model", None)
        if peft_wrapped is not None and hasattr(peft_wrapped, "print_trainable_parameters"):
            peft_wrapped.print_trainable_parameters()

    @staticmethod
    def _release_historical_covariance_sources(peft_config: Any) -> int:
        """Drop Task0 covariance tensors once every target owns its null-space.

        ``get_peft_model`` resolves and copies the required basis into each
        OFT-Null layer synchronously. Keeping the source safetensors attached
        to the PEFT config after that point retains two multi-GiB covariance
        dictionaries on every distributed rank without any later consumer.
        """

        released_bytes = 0
        for attribute in ("visual_covs", "visual_nums", "text_covs", "text_nums"):
            tensors = getattr(peft_config, attribute, None)
            if isinstance(tensors, dict):
                released_bytes += sum(
                    int(tensor.numel()) * int(tensor.element_size())
                    for tensor in tensors.values()
                    if torch.is_tensor(tensor)
                )
            setattr(peft_config, attribute, None)
        return released_bytes

    @staticmethod
    def _is_oftnull_module(module: Any) -> bool:
        return hasattr(module, "oft_null_r") and hasattr(module, "get_base_layer")

    @staticmethod
    def _probe_batch_size(batch: Dict[str, Any]) -> int:
        for key in ("input_ids", "labels"):
            value = batch.get(key)
            if torch.is_tensor(value) and value.ndim >= 1:
                return max(1, int(value.shape[0]))
        for value in batch.values():
            if torch.is_tensor(value) and value.ndim >= 1:
                return max(1, int(value.shape[0]))
        return 1

    @classmethod
    def _split_probe_batch(
        cls,
        batch: Dict[str, Any],
        micro_batch_size: int,
    ) -> List[Dict[str, Any]]:
        """Split only calibration batches, preserving normal training batches."""

        batch_size = cls._probe_batch_size(batch)
        if micro_batch_size <= 0 or batch_size <= micro_batch_size:
            return [batch]
        # Qwen concatenates image patches along a packed dimension rather than
        # the sample dimension. Slice grids and patch rows together; slicing
        # only input_ids/grids leaves the full batch's patches in each chunk.
        packed_ranges = {}
        examples = batch.get("cl_raw_example")
        for value_key, grid_key, media_key in (
            ("pixel_values", "image_grid_thw", "image"),
            ("pixel_values_videos", "video_grid_thw", "video"),
        ):
            values, grids = batch.get(value_key), batch.get(grid_key)
            if values is None and grids is None:
                continue
            if not (torch.is_tensor(values) and torch.is_tensor(grids)):
                raise ValueError(f"Probe batch must provide both {value_key} and {grid_key}")
            if isinstance(examples, list) and len(examples) == batch_size and all(
                isinstance(example, dict) for example in examples
            ):
                counts = []
                for example in examples:
                    media = example.get(media_key)
                    counts.append(0 if not media else 1 if isinstance(media, str) else len(media))
            elif int(grids.shape[0]) == batch_size:
                counts = [1] * batch_size
            else:
                raise ValueError(f"Cannot map packed {grid_key} to samples without cl_raw_example")
            if sum(counts) != int(grids.shape[0]):
                raise ValueError(f"Probe {grid_key} count disagrees with sample media counts")
            grid_offsets = [0]
            for count in counts:
                grid_offsets.append(grid_offsets[-1] + count)
            patch_offsets = [0]
            for count in grids.prod(dim=-1).tolist():
                patch_offsets.append(patch_offsets[-1] + int(count))
            if patch_offsets[-1] != int(values.shape[0]):
                raise ValueError(f"Probe {value_key} rows disagree with {grid_key}")
            packed_ranges[value_key] = [patch_offsets[offset] for offset in grid_offsets]
            packed_ranges[grid_key] = grid_offsets
        chunks: List[Dict[str, Any]] = []
        for start in range(0, batch_size, micro_batch_size):
            end = min(batch_size, start + micro_batch_size)
            chunk: Dict[str, Any] = {}
            for key, value in batch.items():
                if key in packed_ranges:
                    offsets = packed_ranges[key]
                    chunk[key] = value[offsets[start]:offsets[end]]
                elif (
                    torch.is_tensor(value)
                    and value.ndim > 0
                    and int(value.shape[0]) == batch_size
                ):
                    chunk[key] = value[start:end]
                elif isinstance(value, list) and len(value) == batch_size:
                    chunk[key] = value[start:end]
                else:
                    chunk[key] = value
            chunks.append(chunk)
        return chunks

    @staticmethod
    def _probe_backward(trainer: Any, loss: torch.Tensor) -> None:
        deepspeed = getattr(trainer, "deepspeed", None)
        if deepspeed is not None:
            try:
                deepspeed.backward(loss, scale_wrt_gas=False)
            except TypeError:
                deepspeed.backward(loss)
            return
        accelerator = getattr(trainer, "accelerator", None)
        if accelerator is not None:
            accelerator.backward(loss)
            return
        loss.backward()

    @staticmethod
    def _probe_zero_grad(model: nn.Module, trainer: Any) -> None:
        deepspeed = getattr(trainer, "deepspeed", None)
        if deepspeed is not None:
            deepspeed.zero_grad()
            # ZeRO-2 (DeepSpeed 0.18.3) retains reduced gradients between
            # microsteps outside Parameter.grad. Probes never call step().
            # Only H, accumulated in our hooks, should survive each probe.
            optimizer = getattr(deepspeed, "optimizer", None)
            for name in ("all_grad_tensors", "averaged_gradients"):
                partitions = getattr(optimizer, name, None)
                if isinstance(partitions, dict):
                    partitions.clear()
        else:
            model.zero_grad(set_to_none=True)

    def _gradient_probe_specs(self, model: nn.Module) -> List[Dict[str, Any]]:
        specs: List[Dict[str, Any]] = []
        max_dimension = int(
            getattr(self.config, "oftnull_gradient_probe_max_dimension", 0) or 0
        )
        for name, module in model.named_modules():
            if not self._is_oftnull_module(module):
                continue
            base = module.get_base_layer()
            if not isinstance(base, torch.nn.Linear):
                continue
            for adapter_name in module.active_adapters:
                if adapter_name not in module.oft_null_r:
                    continue
                null_space = getattr(module, f"null_space_{adapter_name}", None)
                # Both Task 0 and a verified full intersection operate with U = I.
                if null_space is None and int(getattr(self.config, "cur_task", 0) or 0) > 0:
                    if not getattr(module, "full_history_space", {}).get(adapter_name, False):
                        raise RuntimeError(f"Missing historical basis for {name} after Task 0.")
                    if self._is_rank0():
                        print(f"OFT-Null gradient probe using implicit identity for full historical space: {name}", flush=True)
                dimension = int(base.in_features if null_space is None else null_space.shape[1])
                block_count = int(module.r[adapter_name])
                block_size = int(module.oft_null_block_size[adapter_name])
                if block_count <= 1 or block_size < 2:
                    continue
                if max_dimension > 0 and dimension > max_dimension:
                    if self._is_rank0():
                        logging.warning(
                            "OFT-Null gradient probe skipped %s: null dimension %d exceeds limit %d.",
                            name,
                            dimension,
                            max_dimension,
                        )
                    continue
                if bool(module.block_share[adapter_name]):
                    raise ValueError(
                        "Gradient-guided OFT-Null grouping requires block_share=False; "
                        f"got shared blocks for {name}."
                    )
                specs.append(
                    {
                        "name": name,
                        "module": module,
                        "base": base,
                        "adapter_name": adapter_name,
                        "null_space": null_space,
                        "dimension": dimension,
                        "block_size": block_size,
                        # Sum H=(XU)^T Delta across calibration batches. Since
                        # Z=U^T W^T is fixed during the probe, materialize the
                        # exact dense statistic only once after collection.
                        "gradient": torch.zeros(
                            dimension,
                            int(base.weight.shape[0]),
                            device="cpu",
                            dtype=torch.float32,
                        ),
                        "captures": 0,
                    }
                )
        return specs

    @staticmethod
    def _make_gradient_probe_hook(spec: Dict[str, Any]):
        def hook(module: Any, inputs: tuple, output: Any) -> None:
            if not inputs or not torch.is_tensor(inputs[0]) or not torch.is_tensor(output):
                return
            if not output.requires_grad:
                # Gradient checkpointing recomputes the layer with gradients
                # during backward; only that second invocation is relevant.
                return
            local_x = inputs[0].detach().reshape(-1, inputs[0].shape[-1])
            null_space = spec["null_space"]
            if null_space is None:
                projected = local_x
            else:
                with torch.autocast(device_type=local_x.device.type, enabled=False):
                    projected = local_x.float() @ null_space.to(local_x.device, torch.float32)
            # Retain XU rather than X until the output gradient arrives. Its
            # last dimension is never larger than the ambient input dimension,
            # reducing both retained CPU memory and PCIe traffic.
            if projected.device.type == "cuda":
                projected = projected.to(device="cpu")

            def capture_gradient(delta: torch.Tensor) -> torch.Tensor:
                flat_delta = delta.detach().reshape(-1, delta.shape[-1])
                local_projected = projected.to(device=flat_delta.device, dtype=torch.float32)
                if flat_delta.shape[0] != local_projected.shape[0]:
                    raise RuntimeError(
                        f"OFT-Null gradient probe row mismatch for {spec['name']}: "
                        f"XU={tuple(local_projected.shape)} delta={tuple(flat_delta.shape)}."
                    )
                with torch.autocast(
                    device_type=flat_delta.device.type, enabled=False
                ):
                    h = local_projected.transpose(0, 1) @ flat_delta.float()
                spec["gradient"].add_(
                    h.detach().to(device="cpu", dtype=torch.float32)
                )
                spec["captures"] += 1
                return delta

            output.register_hook(capture_gradient)

        return hook

    @staticmethod
    def _materialize_dense_probe_gradient(
        spec: Dict[str, Any],
        device: torch.device,
    ) -> torch.Tensor:
        """Materialize sum_t skew(H_t Z^T) once, after H reduction."""

        h_sum = spec["gradient"].to(device=device, dtype=torch.float32)
        weight = spec["base"].weight.detach().reshape(
            spec["base"].weight.shape[0], -1
        ).to(device=device, dtype=torch.float32)
        z = weight.transpose(0, 1)
        if spec["null_space"] is not None:
            null_space = spec["null_space"].detach().to(device=device, dtype=torch.float32)
            z = null_space.transpose(0, 1) @ z
        dense_gradient = cayley_skew_gradient(h_sum, z)
        return dense_gradient.to(device="cpu", dtype=torch.float32)

    @staticmethod
    def _reduce_probe_gradients_to_owners(
        specs: List[Dict[str, Any]],
        owners: List[int],
    ) -> None:
        import torch.distributed as dist

        if not (dist.is_available() and dist.is_initialized()):
            return
        rank = int(dist.get_rank())
        backend = str(dist.get_backend()).lower()
        for spec, owner in zip(specs, owners):
            if "nccl" in backend:
                device = spec["base"].weight.device
                reduced = spec["gradient"].to(device=device)
                captures = torch.tensor(
                    float(spec["captures"]), device=device, dtype=torch.float32
                )
            else:
                reduced = spec["gradient"]
                captures = torch.tensor(float(spec["captures"]), dtype=torch.float32)
            dist.reduce(reduced, dst=int(owner), op=dist.ReduceOp.SUM)
            dist.reduce(captures, dst=int(owner), op=dist.ReduceOp.SUM)
            if rank == int(owner):
                spec["gradient"] = reduced.to(device="cpu", dtype=torch.float32)
                spec["captures"] = int(captures.item())
            else:
                spec["gradient"] = None
                spec["captures"] = 0

    def _gradient_grouping_device(self, spec: Dict[str, Any]) -> torch.device:
        raw = str(
            getattr(self.config, "oftnull_gradient_grouping_device", "auto") or "auto"
        ).strip().lower()
        if raw == "cpu":
            return torch.device("cpu")
        if raw not in {"auto", "cuda", "gpu"} and not raw.startswith("cuda:"):
            raise ValueError(
                "oftnull_gradient_grouping_device must be auto/cpu/cuda/cuda:N, "
                f"got {raw!r}."
            )
        if not torch.cuda.is_available():
            return torch.device("cpu")
        if raw.startswith("cuda:"):
            return torch.device(raw)
        base_device = spec["base"].weight.device
        if base_device.type == "cuda":
            return base_device
        return torch.device("cuda", torch.cuda.current_device())

    @staticmethod
    def _gradient_grouping_owners(specs: List[Dict[str, Any]]) -> tuple[int, int, List[int]]:
        """Load-balance exact per-layer grouping across distributed ranks."""

        import torch.distributed as dist

        if not (dist.is_available() and dist.is_initialized()):
            return 0, 1, [0] * len(specs)
        rank = int(dist.get_rank())
        world_size = int(dist.get_world_size())
        owners = [0] * len(specs)
        loads = [0] * world_size
        # Dense affinity and swap work are both approximately proportional to m^2.
        for layer_index in sorted(
            range(len(specs)),
            key=lambda index: int(specs[index]["dimension"]) ** 2,
            reverse=True,
        ):
            owner = min(range(world_size), key=lambda candidate: (loads[candidate], candidate))
            owners[layer_index] = owner
            loads[owner] += int(specs[layer_index]["dimension"]) ** 2
        return rank, world_size, owners

    @staticmethod
    def _broadcast_gradient_grouped_permutations(
        specs: List[Dict[str, Any]],
        owners: List[int],
    ) -> None:
        import torch.distributed as dist

        if not (dist.is_available() and dist.is_initialized()):
            return
        for spec, owner in zip(specs, owners):
            module = spec["module"]
            adapter_name = spec["adapter_name"]
            dist.broadcast(
                module.oft_null_permutation[adapter_name].data,
                src=int(owner),
            )
            dist.broadcast(
                module.oft_null_permutation_inverse[adapter_name].data,
                src=int(owner),
            )

    @staticmethod
    def _gather_gradient_grouping_summaries(
        summaries: List[str],
        world_size: int,
    ) -> List[str]:
        import torch.distributed as dist

        if world_size <= 1 or not (dist.is_available() and dist.is_initialized()):
            return summaries
        gathered: List[Any] = [None] * world_size
        dist.all_gather_object(gathered, summaries)
        return [summary for rank_summaries in gathered for summary in rank_summaries]

    def prepare_before_training(
        self,
        model: nn.Module,
        context: CLContext,
        *,
        trainer: Any,
    ) -> None:
        """Construct and freeze one gradient-guided permutation before Task training."""

        del context
        if self._gradient_permutation_prepared:
            return
        max_batches = int(
            getattr(self.config, "oftnull_gradient_probe_batches", 4) or 0
        )
        if max_batches == 0:
            raise ValueError(
                "oftnull_gradient_probe_batches must be non-zero for gradient-guided "
                "grouping; use a negative value to probe the complete train loader."
            )
        probe_fraction = float(
            getattr(self.config, "oftnull_gradient_probe_fraction", 0.0) or 0.0
        )
        if probe_fraction < 0.0 or probe_fraction > 1.0:
            raise ValueError(
                "oftnull_gradient_probe_fraction must be in [0, 1], "
                f"got {probe_fraction}."
            )
        engine = getattr(trainer, "deepspeed", None)
        if engine is not None and self._is_rank0():
            print(
                f"NOFT training engine: ZeRO={engine.zero_optimization_stage()} "
                f"per_device={engine.train_micro_batch_size_per_gpu()} "
                f"accumulation={engine.gradient_accumulation_steps()} "
                f"global_batch={engine.train_batch_size()} "
                f"trainable={sum(p.numel() for p in model.parameters() if p.requires_grad)}",
                flush=True,
            )
        specs = self._gradient_probe_specs(model)
        if not specs:
            raise RuntimeError("No eligible projection for the required gradient-guided permutation.")
        basis_kind = "historical" if int(getattr(self.config, "cur_task", 0) or 0) else "identity"
        implicit_count = sum(s["null_space"] is None for s in specs)

        handles = [
            spec["module"].register_forward_hook(self._make_gradient_probe_hook(spec))
            for spec in specs
        ]
        probe_model = getattr(trainer, "model_wrapped", None) or getattr(trainer, "model", model)
        was_training = bool(probe_model.training)
        processed_batches = 0
        local_examples = 0
        started = time.perf_counter()
        try:
            # LLaMA only enables gradient checkpointing while ``training`` is
            # true. A blanket eval() here retains the full 2048-token graph and
            # can exhaust a 48-GiB GPU before backward. Keep checkpointing on,
            # while disabling Dropout explicitly so the calibration gradient
            # remains deterministic like an eval-mode probe.
            probe_model.train()
            for probe_module in probe_model.modules():
                if isinstance(probe_module, torch.nn.modules.dropout._DropoutNd):
                    probe_module.eval()
            loader = trainer.get_train_dataloader()
            try:
                loader_batches = int(len(loader))
            except (TypeError, AttributeError):
                loader_batches = 0
            effective_max_batches = max_batches
            if probe_fraction > 0.0:
                if loader_batches <= 0:
                    raise RuntimeError(
                        "A sized train dataloader is required when "
                        "oftnull_gradient_probe_fraction is enabled."
                    )
                fraction_batches = max(
                    1, int(math.ceil(loader_batches * probe_fraction))
                )
                effective_max_batches = (
                    fraction_batches
                    if max_batches < 0
                    else min(max_batches, fraction_batches)
                )
            target_batches = (
                min(loader_batches, effective_max_batches)
                if loader_batches > 0 and effective_max_batches > 0
                else loader_batches
            )
            log_interval = max(
                1,
                int(
                    getattr(
                        self.config,
                        "oftnull_gradient_probe_log_interval",
                        25,
                    )
                    or 25
                ),
            )
            if self._is_rank0():
                target_text = str(target_batches) if target_batches > 0 else "unknown"
                configured_micro_batch = int(
                    getattr(
                        self.config,
                        "oftnull_gradient_probe_micro_batch_size",
                        0,
                    )
                    or 0
                )
                print(
                    "OFT-Null gradient probe started: "
                    f"task={getattr(self.config, 'cur_task', 0)} "
                    f"basis={basis_kind} "
                    f"target_batches={target_text} layers={len(specs)} "
                    f"micro_batch_size={configured_micro_batch or 'full'} implicit_identity={implicit_count}.",
                    flush=True,
                )
            self._probe_zero_grad(probe_model, trainer)
            for batch_index, batch in enumerate(loader):
                if (
                    effective_max_batches > 0
                    and batch_index >= effective_max_batches
                ):
                    break
                batch = trainer._prepare_inputs(batch)
                micro_batch_size = int(
                    getattr(
                        self.config,
                        "oftnull_gradient_probe_micro_batch_size",
                        0,
                    )
                    or 0
                )
                for probe_batch in self._split_probe_batch(batch, micro_batch_size):
                    batch_weight = float(self._probe_batch_size(probe_batch))
                    local_examples += int(batch_weight)
                    with torch.enable_grad():
                        context_manager = getattr(
                            trainer, "compute_loss_context_manager", None
                        )
                        if callable(context_manager):
                            with context_manager():
                                loss = trainer.compute_loss(probe_model, probe_batch)
                        else:
                            loss = trainer.compute_loss(probe_model, probe_batch)
                        if isinstance(loss, tuple):
                            loss = loss[0]
                        if not torch.is_tensor(loss):
                            raise RuntimeError(
                                "OFT-Null calibration probe did not produce a tensor loss."
                            )
                        self._probe_backward(trainer, loss * batch_weight)
                    self._probe_zero_grad(probe_model, trainer)
                processed_batches += 1
                if self._is_rank0() and (
                    processed_batches == 1 or processed_batches % log_interval == 0
                    or (target_batches > 0 and processed_batches == target_batches)
                ):
                    elapsed = time.perf_counter() - started
                    seconds_per_batch = elapsed / float(processed_batches)
                    eta_seconds = (
                        seconds_per_batch * (target_batches - processed_batches)
                        if target_batches > 0
                        else float("nan")
                    )
                    print(
                        "OFT-Null gradient probe progress: "
                        f"batch={processed_batches}/{target_batches or '?'} "
                        f"local_examples={local_examples} "
                        f"seconds_per_batch={seconds_per_batch:.2f} "
                        f"eta_seconds={eta_seconds:.0f}",
                        flush=True,
                    )
        finally:
            for handle in handles:
                handle.remove()
            self._probe_zero_grad(probe_model, trainer)
            if was_training:
                probe_model.train()
            else:
                probe_model.eval()

        if processed_batches == 0:
            raise RuntimeError("OFT-Null gradient probe consumed no calibration batches.")
        probe_seconds = time.perf_counter() - started
        rank, world_size, owners = self._gradient_grouping_owners(specs)
        if self._is_rank0():
            print(f"OFT-Null collecting probe gradients across {world_size} ranks "
                  f"after {local_examples} examples on rank 0.", flush=True)
        reduce_started = time.perf_counter()
        self._reduce_probe_gradients_to_owners(specs, owners)
        reduce_seconds = time.perf_counter() - reduce_started

        restarts = int(
            getattr(self.config, "oftnull_gradient_grouping_restarts", oftnull.GROUPING_RESTARTS) or 1
        )
        candidate_topk = int(
            getattr(self.config, "oftnull_gradient_grouping_candidate_topk", oftnull.GROUPING_CANDIDATE_TOPK) or 1
        )
        max_swaps = int(
            getattr(self.config, "oftnull_gradient_grouping_max_swaps", oftnull.GROUPING_MAX_SWAPS) or 0
        )
        scan_chunk_size = int(
            getattr(self.config, "oftnull_gradient_grouping_scan_chunk_size", 1024)
            or 1024
        )
        seed = int(getattr(self.config, "oftnull_gradient_grouping_seed", 0) or 0)
        summaries: List[str] = []
        grouping_started = time.perf_counter()
        for layer_index, spec in enumerate(specs):
            owner = owners[layer_index]
            if rank != owner:
                continue
            if int(spec["captures"]) <= 0:
                raise RuntimeError(
                    f"OFT-Null gradient probe captured no output gradient for {spec['name']}."
                )
            grouping_device = self._gradient_grouping_device(spec)
            materialization_device = grouping_device
            try:
                dense_gradient = self._materialize_dense_probe_gradient(
                    spec, materialization_device
                )
            except torch.cuda.OutOfMemoryError:
                if materialization_device.type != "cuda":
                    raise
                torch.cuda.empty_cache()
                logging.warning(
                    "OFT-Null dense gradient materialization ran out of memory on %s "
                    "for %s; falling back to CPU.",
                    materialization_device,
                    spec["name"],
                )
                materialization_device = torch.device("cpu")
                dense_gradient = self._materialize_dense_probe_gradient(
                    spec, materialization_device
                )
            # Release accumulated H before allocating affinity and the grouping
            # workspace for this layer.
            spec["gradient"] = None
            gradient_scale = float(dense_gradient.abs().max().item())
            affinity = dense_gradient
            if gradient_scale > 0.0:
                affinity.div_(gradient_scale).square_()
            else:
                affinity.zero_()
            current_order = spec["module"].oft_null_permutation_inverse[
                spec["adapter_name"]
            ].detach().to(device="cpu", dtype=torch.long)
            current_blocks = [
                current_order[start : start + spec["block_size"]].tolist()
                for start in range(0, spec["dimension"], spec["block_size"])
            ]
            current_score = partition_score(affinity, current_blocks)
            total_score = float(torch.triu(affinity, diagonal=1).sum().item())
            current_retention = current_score / total_score if total_score > 0.0 else 0.0
            try:
                result = gradient_guided_partition(
                    affinity,
                    spec["block_size"],
                    restarts=restarts,
                    candidate_topk=candidate_topk,
                    max_swaps=max_swaps,
                    seed=seed + layer_index,
                    device=grouping_device,
                    scan_chunk_size=scan_chunk_size,
                )
            except torch.cuda.OutOfMemoryError:
                if grouping_device.type != "cuda":
                    raise
                torch.cuda.empty_cache()
                logging.warning(
                    "OFT-Null gradient grouping ran out of memory on %s for %s; "
                    "falling back to CPU.",
                    grouping_device,
                    spec["name"],
                )
                grouping_device = torch.device("cpu")
                result = gradient_guided_partition(
                    affinity,
                    spec["block_size"],
                    restarts=restarts,
                    candidate_topk=candidate_topk,
                    max_swaps=max_swaps,
                    seed=seed + layer_index,
                    device=grouping_device,
                    scan_chunk_size=scan_chunk_size,
                )
            if total_score > 0.0 and result.score + 1e-12 >= current_score:
                setter = getattr(spec["module"], "set_oftnull_permutation_order", None)
                if not callable(setter):
                    raise RuntimeError(
                        f"OFT-Null layer {spec['name']} cannot install a fixed basis order."
                    )
                setter(spec["adapter_name"], result.order)
                final_retention = result.retention
                selection = f"gradient_restart_{result.restart}"
            else:
                # Keep the current order for a zero gradient or a worse partition.
                final_retention = current_retention
                selection = "initial_fallback"
            summaries.append(
                f"{spec['name']}:m={spec['dimension']} b={spec['block_size']} "
                f"retained={final_retention:.2%} initial={current_retention:.2%} "
                f"captures={spec['captures']} selection={selection} materialize_device={materialization_device} "
                f"device={grouping_device} owner_rank={owner}"
            )
            # Dense probe statistics are no longer needed once this layer's
            # fixed order has been installed.
            del affinity, dense_gradient, result
            if len(summaries) == 1 or len(summaries) % 10 == 0:
                print(f"OFT-Null grouping rank={rank} layers={len(summaries)}/{owners.count(rank)}", flush=True)

        self._broadcast_gradient_grouped_permutations(specs, owners)
        # Also synchronize any non-gradient fallback permutations using the
        # existing OFT-Null checkpoint convention after every rank has the
        # owner-computed guided permutations.
        self._sync_oftnull_permutations(model)
        summaries = self._gather_gradient_grouping_summaries(summaries, world_size)
        guided = sum("selection=gradient_" in line for line in summaries)
        if not guided and self._is_rank0():
            logging.warning("NOFT kept the initial permutation for every projection.")
        grouping_seconds = time.perf_counter() - grouping_started
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._gradient_permutation_prepared = True
        if self._is_rank0():
            random_expectations = sorted(
                {
                    (spec["block_size"] - 1) / float(spec["dimension"] - 1)
                    for spec in specs
                    if spec["dimension"] > 1
                }
            )
            print(
                "OFT-Null gradient-guided permutation complete: "
                f"batches={processed_batches} layers={len(specs)} guided={guided} "
                f"restarts={restarts} candidate_topk={candidate_topk} max_swaps={max_swaps} "
                f"probe_seconds={probe_seconds:.2f} "
                f"reduce_seconds={reduce_seconds:.2f} "
                f"grouping_seconds={grouping_seconds:.2f} "
                f"total_seconds={time.perf_counter() - started:.2f} "
                f"random_expected_retention={random_expectations}",
                flush=True,
            )
            for summary in summaries:
                print(f"  {summary}", flush=True)

    def _covariance_dtype(self) -> torch.dtype:
        raw = str(getattr(self.config, "covariance_dtype", "fp32") or "fp32").strip().lower()
        if raw in ("bf16", "bfloat16"):
            return torch.bfloat16
        if raw in ("fp16", "float16", "half"):
            return torch.float16
        return torch.float32

    def _make_covariance_hook(self, name: str):
        def hook(module: Any, inputs: tuple, output: Any) -> None:
            if not self._force_covariance_capture or not inputs:
                return
            raw_x = inputs[0]
            if not torch.is_tensor(raw_x) or raw_x.numel() == 0:
                return

            base = module.get_base_layer() if hasattr(module, "get_base_layer") else module
            if not isinstance(base, torch.nn.Linear):
                # Modality masks describe the multimodal LLM token sequence;
                # they are intentionally not applied to Conv2d features.
                return

            flat_x = raw_x.detach().reshape(-1, raw_x.size(-1))
            cov_dtype = self._covariance_dtype()
            for modality in self._MODALITIES:
                mask = self._modality_masks.get(modality)
                if mask is None or mask.numel() != flat_x.size(0):
                    continue
                selected_x = flat_x[mask.to(device=flat_x.device).reshape(-1)]
                if selected_x.numel() == 0:
                    continue
                selected_x = selected_x.to(dtype=cov_dtype)
                modality_inputs = self._cov_inputs[modality]
                modality_counts = self._cov_counts[modality]
                accumulator = modality_inputs.get(name)
                if accumulator is None:
                    accumulator = torch.zeros(
                        (selected_x.size(-1), selected_x.size(-1)),
                        device=selected_x.device,
                        dtype=cov_dtype,
                    )
                    modality_inputs[name] = accumulator
                    modality_counts[name] = torch.tensor(
                        0.0, device=selected_x.device, dtype=torch.float32
                    )
                elif accumulator.device != selected_x.device or accumulator.dtype != cov_dtype:
                    accumulator = accumulator.to(
                        device=selected_x.device, dtype=cov_dtype
                    )
                    modality_inputs[name] = accumulator

                # Accumulate directly into the persistent matrix. This avoids
                # allocating both x.T @ x and old + cov for every batch.
                accumulator.addmm_(selected_x.transpose(0, 1), selected_x)
                count = modality_counts[name]
                if count.device != selected_x.device:
                    count = count.to(selected_x.device)
                    modality_counts[name] = count
                count.add_(selected_x.size(0))
                self._cov_synced = False

        return hook

    def _reset_covariance_stats(self) -> None:
        for modality in self._MODALITIES:
            self._cov_inputs[modality].clear()
            self._cov_counts[modality].clear()
        self._cov_synced = False

    @staticmethod
    def _resolve_model_attribute(model: nn.Module, name: str) -> Any:
        resolver = getattr(model, "_get_attr_recursive", None)
        if callable(resolver):
            value = resolver(name)
            if value is not None:
                return value
        return getattr(model, name, None)

    def _is_qwen3vl_model(self, model: nn.Module) -> bool:
        """Identify native Qwen3-VL without changing legacy backbone paths."""
        configured_backbone = str(
            getattr(self.config, "backbone", "") or ""
        ).strip().lower().replace("-", "")
        if configured_backbone == "qwen3vl":
            return True
        model_config = self._resolve_model_attribute(model, "config")
        model_type = str(
            getattr(model_config, "model_type", "") or ""
        ).strip().lower().replace("-", "_")
        return model_type in {"qwen3_vl", "qwen3_vl_moe"}

    def _build_qwen3vl_modality_masks(
        self,
        model: nn.Module,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
    ) -> None:
        """Build masks for Qwen's already-expanded native vision tokens.

        Unlike LLaVA, Qwen keeps one ``image_token_id`` in ``input_ids`` for
        every visual hidden-state row, so no patch-count expansion is needed.
        Only the first valid token of the complete sequence is excluded, and
        only from text covariance; visual boundary tokens remain untouched.
        """
        if attention_mask is None:
            valid = torch.ones_like(input_ids, dtype=torch.bool)
        else:
            valid = attention_mask.to(device=input_ids.device, dtype=torch.bool)

        model_config = self._resolve_model_attribute(model, "config")
        visual = torch.zeros_like(input_ids, dtype=torch.bool)
        visual_token_ids = []
        for attribute in ("image_token_id", "video_token_id"):
            token_id = getattr(model_config, attribute, None)
            if token_id is not None:
                visual_token_ids.append(int(token_id))
        if not visual_token_ids:
            raise ValueError(
                "Qwen3-VL covariance collection requires image_token_id or "
                "video_token_id on the model config."
            )
        for token_id in visual_token_ids:
            visual |= input_ids.eq(token_id)
        visual &= valid
        text = valid & ~visual

        # Use the first valid position rather than hard-coding column zero so
        # this remains correct if a caller supplies left-padded Qwen batches.
        rows_with_tokens = valid.any(dim=1)
        row_indices = torch.where(rows_with_tokens)[0]
        if row_indices.numel() > 0:
            first_valid = valid.to(dtype=torch.int64).argmax(dim=1)
            text[row_indices, first_valid[row_indices]] = False

        self._modality_masks["visual"] = visual
        self._modality_masks["text"] = text

    def _build_modality_masks(
        self,
        model: nn.Module,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        images: Any,
    ) -> None:
        """Build visual/text masks aligned with the backbone's LM sequence."""
        self._modality_masks = {modality: None for modality in self._MODALITIES}
        if not torch.is_tensor(input_ids) or input_ids.ndim != 2:
            return

        if self._is_qwen3vl_model(model):
            self._build_qwen3vl_modality_masks(model, input_ids, attention_mask)
            return

        if images is None:
            return

        get_vision_tower = self._resolve_model_attribute(model, "get_vision_tower")
        vision_tower = get_vision_tower() if callable(get_vision_tower) else None
        patches_per_image = int(getattr(vision_tower, "num_patches", 576) or 576)

        if isinstance(images, list) or (torch.is_tensor(images) and images.ndim == 5):
            visual_lengths = [
                int(image.shape[0]) * patches_per_image
                for image in images
                if torch.is_tensor(image) and image.ndim > 0
            ]
        else:
            batch_images = (
                int(images.shape[0])
                if torch.is_tensor(images) and images.ndim > 0
                else input_ids.shape[0]
            )
            visual_lengths = [patches_per_image] * batch_images

        if not visual_lengths:
            return

        if attention_mask is None:
            valid_input = torch.ones_like(input_ids, dtype=torch.bool)
        else:
            valid_input = attention_mask.to(device=input_ids.device, dtype=torch.bool)

        model_config = self._resolve_model_attribute(model, "config")
        max_length = getattr(model_config, "tokenizer_model_max_length", None)
        max_length = int(max_length) if max_length is not None else None
        padding_side = str(getattr(model_config, "tokenizer_padding_side", "right") or "right")

        visual_rows: List[torch.Tensor] = []
        text_rows: List[torch.Tensor] = []
        visual_index = 0
        for row_ids, row_valid in zip(input_ids, valid_input):
            row_ids = row_ids[row_valid]
            visual_parts: List[torch.Tensor] = []
            text_parts: List[torch.Tensor] = []
            image_positions = torch.where(row_ids == IMAGE_TOKEN_INDEX)[0].tolist()
            if not image_positions:
                length = int(row_ids.numel())
                visual_parts.append(torch.zeros(length, device=input_ids.device, dtype=torch.bool))
                text_parts.append(torch.ones(length, device=input_ids.device, dtype=torch.bool))
                # Keep progression aligned with multimodal input preparation.
                visual_index += 1
            else:
                previous = 0
                for image_position in image_positions:
                    text_length = int(image_position - previous)
                    visual_parts.append(torch.zeros(text_length, device=input_ids.device, dtype=torch.bool))
                    text_parts.append(torch.ones(text_length, device=input_ids.device, dtype=torch.bool))
                    visual_length = (
                        visual_lengths[visual_index]
                        if visual_index < len(visual_lengths)
                        else patches_per_image
                    )
                    visual_parts.append(torch.ones(visual_length, device=input_ids.device, dtype=torch.bool))
                    text_parts.append(torch.zeros(visual_length, device=input_ids.device, dtype=torch.bool))
                    visual_index += 1
                    previous = image_position + 1
                text_length = int(row_ids.numel() - previous)
                visual_parts.append(torch.zeros(text_length, device=input_ids.device, dtype=torch.bool))
                text_parts.append(torch.ones(text_length, device=input_ids.device, dtype=torch.bool))

            visual_row = torch.cat(visual_parts)
            text_row = torch.cat(text_parts)
            if max_length is not None:
                visual_row = visual_row[:max_length]
                text_row = text_row[:max_length]
            visual_rows.append(visual_row)
            text_rows.append(text_row)

        if not visual_rows:
            return
        padded_length = max(int(row.numel()) for row in visual_rows)

        def pad_rows(rows: List[torch.Tensor]) -> torch.Tensor:
            padded = torch.zeros(
                (len(rows), padded_length), device=input_ids.device, dtype=torch.bool
            )
            for index, row in enumerate(rows):
                if padding_side == "left":
                    padded[index, padded_length - row.numel() :] = row
                else:
                    padded[index, : row.numel()] = row
            return padded

        self._modality_masks["visual"] = pad_rows(visual_rows)
        self._modality_masks["text"] = pad_rows(text_rows)

    @staticmethod
    def _is_rank0() -> bool:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            return dist.get_rank() == 0
        return True

    def _post_train_covariance_max_batches(self) -> int:
        raw = getattr(self.config, "post_train_covariance_max_batches", 0)
        try:
            return max(0, int(raw or 0))
        except (TypeError, ValueError):
            return 0

    def _post_train_covariance_batch_multiplier(self) -> int:
        raw = getattr(self.config, "post_train_covariance_batch_multiplier", 1)
        overrides = getattr(
            self.config, "post_train_covariance_batch_multiplier_by_task", {}
        )
        if isinstance(overrides, dict):
            benchmark = str(getattr(self.config, "benchmark", "") or "").strip().lower()
            task_overrides = overrides.get(benchmark, {})
            if isinstance(task_overrides, dict):
                task_id = int(getattr(self.config, "cur_task", 0) or 0)
                raw = task_overrides.get(task_id, task_overrides.get(str(task_id), raw))
        try:
            return max(1, int(raw or 1))
        except (TypeError, ValueError):
            return 1

    def _post_train_covariance_batch_size(self, train_per_device: int) -> int:
        raw = getattr(self.config, "post_train_covariance_batch_size", 0)
        overrides = getattr(
            self.config, "post_train_covariance_batch_size_by_task", {}
        )
        if isinstance(overrides, dict):
            benchmark = str(getattr(self.config, "benchmark", "") or "").strip().lower()
            task_overrides = overrides.get(benchmark, {})
            if isinstance(task_overrides, dict):
                task_id = int(getattr(self.config, "cur_task", 0) or 0)
                raw = task_overrides.get(task_id, task_overrides.get(str(task_id), raw))
        try:
            explicit = int(raw or 0)
        except (TypeError, ValueError):
            explicit = 0
        if explicit > 0:
            return max(1, explicit)
        return train_per_device * self._post_train_covariance_batch_multiplier()

    def _post_train_covariance_batch_candidates(self, train_per_device: int) -> List[int]:
        candidate = self._post_train_covariance_batch_size(train_per_device)
        candidates: List[int] = []
        while True:
            if candidate not in candidates:
                candidates.append(candidate)
            if candidate == 1:
                return candidates
            candidate = max(1, candidate // 2)

    def _get_post_train_covariance_dataloader(
        self,
        trainer: Any,
        covariance_per_device: Optional[int] = None,
    ) -> tuple[Any, int, int]:
        """Build a covariance-only loader without changing training settings."""
        args = trainer.args
        train_per_device = int(args.per_device_train_batch_size)
        if covariance_per_device is None:
            covariance_per_device = self._post_train_covariance_batch_size(train_per_device)
        covariance_per_device = max(1, int(covariance_per_device))
        original_internal_batch = int(trainer._train_batch_size)
        batch_ratio = covariance_per_device / float(train_per_device)

        try:
            # Trainer.get_train_dataloader() reads both values: the internal
            # batch controls DataLoader batching, while TrainingArguments is
            # used by LLaVA's modality-length sampler.
            trainer._train_batch_size = max(
                1, int(round(original_internal_batch * batch_ratio))
            )
            args.per_device_train_batch_size = covariance_per_device
            loader = trainer.get_train_dataloader()
        finally:
            trainer._train_batch_size = original_internal_batch
            args.per_device_train_batch_size = train_per_device

        return loader, train_per_device, covariance_per_device

    @staticmethod
    def _distributed_oom_flag_tensor(model: nn.Module) -> torch.Tensor:
        import torch.distributed as dist

        backend = (
            str(dist.get_backend()).lower()
            if dist.is_available() and dist.is_initialized()
            else ""
        )
        if backend == "nccl":
            device = next(
                (parameter.device for parameter in model.parameters() if parameter.is_cuda),
                torch.device("cuda", torch.cuda.current_device()),
            )
        else:
            device = torch.device("cpu")
        return torch.zeros(1, dtype=torch.int32, device=device)

    @staticmethod
    def _any_rank_oom(flag: torch.Tensor, local_oom: bool) -> bool:
        import torch.distributed as dist

        flag.fill_(1 if local_oom else 0)
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        return bool(flag.item())

    def _release_post_train_training_memory(self, model: nn.Module, trainer: Any) -> None:
        """Release optimization-only CUDA state before covariance collection."""
        if trainer is None:
            return

        deepspeed = getattr(trainer, "deepspeed", None)
        try:
            if deepspeed is not None:
                deepspeed.zero_grad()
            else:
                model.zero_grad(set_to_none=True)
        except (TypeError, AttributeError):
            model.zero_grad(set_to_none=True)
        for parameter in model.parameters():
            parameter.grad = None

        optimizer = getattr(trainer, "optimizer", None)
        if optimizer is None and deepspeed is not None:
            optimizer = getattr(deepspeed, "optimizer", None)
        trainable_parameters = [
            parameter for parameter in model.parameters() if parameter.requires_grad
        ]
        cleared_states = self._clear_optimizer_state(optimizer, trainable_parameters)

        # Training is over. Drop every remaining owner of optimizer/master-weight
        # and scheduler buffers; model forward and checkpoint export do not use
        # them. Accelerate otherwise keeps wrappers alive in its private lists.
        trainer.optimizer = None
        trainer.lr_scheduler = None
        if deepspeed is not None:
            deepspeed.optimizer = None
            deepspeed.lr_scheduler = None
        accelerator = getattr(trainer, "accelerator", None)
        if accelerator is not None:
            for attribute in ("_optimizers", "_schedulers"):
                collection = getattr(accelerator, attribute, None)
                if isinstance(collection, list):
                    collection.clear()

        del optimizer, trainable_parameters
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        if self._is_rank0():
            print(
                "OFT-Null released post-training gradients and optimizer state "
                f"before covariance collection; cleared_optimizer_states={cleared_states}.",
                flush=True,
            )

    @staticmethod
    def _park_finalized_null_spaces(
        model: nn.Module,
        *,
        cuda_only: bool = True,
    ) -> tuple[List[tuple[nn.Module, str, torch.Tensor]], int]:
        """Temporarily remove finalized null-space buffers from accelerator memory.

        Once the task adapter has been merged and reset to identity, covariance
        collection bypasses it entirely.  Keeping every historical basis on the
        GPU during that pass is therefore wasteful (and is especially expensive
        for Qwen3-VL's 12288-wide FFN projections).  Store the bases on CPU and
        leave ``None`` in the registered buffer slots so distributed wrappers do
        not try to broadcast mixed-device buffers on the next forward.

        The caller restores the CPU tensors after the covariance-only forward
        pass.  They remain usable by PEFT's final ``merge_and_unload`` export and
        are non-persistent, so this does not change checkpoint contents.
        """

        parked: List[tuple[nn.Module, str, torch.Tensor]] = []
        parked_bytes = 0
        try:
            for module in model.modules():
                buffers = getattr(module, "_buffers", None)
                if not isinstance(buffers, dict):
                    continue
                for name, tensor in list(buffers.items()):
                    if not name.startswith("null_space_") or not torch.is_tensor(tensor):
                        continue
                    if cuda_only and not tensor.is_cuda:
                        continue
                    cpu_tensor = tensor.detach().to(device="cpu", copy=True)
                    parked_bytes += int(tensor.numel()) * int(tensor.element_size())
                    buffers[name] = None
                    parked.append((module, name, cpu_tensor))
        except Exception:
            OftnullIntegration._restore_parked_null_spaces(parked)
            raise
        return parked, parked_bytes

    @staticmethod
    def _restore_parked_null_spaces(
        parked: List[tuple[nn.Module, str, torch.Tensor]],
    ) -> None:
        """Restore parked bases as CPU buffers for the final merged export."""

        for module, name, cpu_tensor in parked:
            module._buffers[name] = cpu_tensor

    @contextmanager
    def _bypass_finalized_adapters_for_covariance(self, model: nn.Module):
        """Skip identity OFT adapters after their rotations were merged into W."""
        if not self._final_merge_complete:
            raise RuntimeError(
                "OFT-Null adapters may only be bypassed after the final merge."
            )

        adapter_states = []
        for module in model.modules():
            if not self._is_oftnull_module(module):
                continue
            # Disabling a PEFT layer that is marked as merged asks its forward
            # path to unmerge first, which would mutate the base weight.  The
            # task-end merge_and_reinitialize path intentionally leaves these
            # layers unmerged, so reject any unexpected state here.
            if bool(getattr(module, "merged", False)):
                raise RuntimeError(
                    "Cannot bypass a merged OFT-Null adapter during covariance collection."
                )
            adapter_states.append((module, bool(module.disable_adapters)))

        for module, _ in adapter_states:
            module.enable_adapters(False)
        try:
            yield len(adapter_states)
        finally:
            # Restore the exact pre-pass state before checkpoint export, even
            # when covariance collection raises a normal Python exception.
            for module, was_disabled in adapter_states:
                module.enable_adapters(not was_disabled)

    def _recompute_covariance_with_final_model(self, model: nn.Module, trainer: Any) -> bool:
        if trainer is None:
            logging.warning("OFT-Null final covariance recompute skipped: trainer is None.")
            return False

        self._release_post_train_training_memory(model, trainer)
        max_batches = self._post_train_covariance_max_batches()
        was_training = bool(getattr(model, "training", False))
        self._force_covariance_capture = True
        train_per_device = int(trainer.args.per_device_train_batch_size)
        batch_candidates = self._post_train_covariance_batch_candidates(train_per_device)
        loader_seconds = 0.0
        covariance_per_device = batch_candidates[0]
        n_batches = 0
        parked_null_spaces: List[tuple[nn.Module, str, torch.Tensor]] = []

        try:
            parked_null_spaces, parked_null_space_bytes = self._park_finalized_null_spaces(model)
            if parked_null_space_bytes > 0 and self._is_rank0():
                print(
                    "OFT-Null parked finalized null-space buffers on CPU before "
                    f"covariance collection: {parked_null_space_bytes / (1024 ** 3):.2f} GiB per rank.",
                    flush=True,
                )
            model.eval()
            if torch.cuda.is_available():
                gc.collect()
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()

            collection_started = time.perf_counter()
            oom_flag = self._distributed_oom_flag_tensor(model)
            succeeded = False
            for attempt, candidate in enumerate(batch_candidates):
                self._reset_covariance_stats()
                self._modality_masks = {
                    modality: None for modality in self._MODALITIES
                }
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                try:
                    loader_started = time.perf_counter()
                    loader, train_per_device, covariance_per_device = (
                        self._get_post_train_covariance_dataloader(trainer, candidate)
                    )
                    loader_seconds += time.perf_counter() - loader_started
                except Exception as error:
                    logging.warning(
                        "OFT-Null final covariance recompute skipped: failed to build "
                        "train dataloader: %s",
                        error,
                    )
                    return False

                if self._is_rank0():
                    limit = "all batches" if max_batches <= 0 else f"{max_batches} batch(es)"
                    print(
                        "OFT-Null recomputing covariance with final task model "
                        f"over {limit}; per-device batch size={covariance_per_device} "
                        f"(training={train_per_device}, attempt={attempt + 1}/"
                        f"{len(batch_candidates)}).",
                        flush=True,
                    )

                attempt_oom = False
                n_batches = 0
                with self._bypass_finalized_adapters_for_covariance(model), torch.no_grad():
                    for batch in loader:
                        local_oom = False
                        try:
                            batch = trainer._prepare_inputs(batch)
                            batch = dict(batch)
                            batch.pop("labels", None)
                            model(**batch)
                        except torch.cuda.OutOfMemoryError:
                            local_oom = True

                        if self._any_rank_oom(oom_flag, local_oom):
                            attempt_oom = True
                            break
                        n_batches += 1
                        if max_batches > 0 and n_batches >= max_batches:
                            break

                if not attempt_oom:
                    succeeded = True
                    break

                self._reset_covariance_stats()
                self._modality_masks = {
                    modality: None for modality in self._MODALITIES
                }
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if self._is_rank0():
                    next_batch = (
                        batch_candidates[attempt + 1]
                        if attempt + 1 < len(batch_candidates)
                        else None
                    )
                    if next_batch is not None:
                        logging.warning(
                            "OFT-Null covariance OOM fallback: per-device batch %d -> %d.",
                            covariance_per_device,
                            next_batch,
                        )
                    else:
                        logging.warning(
                            "OFT-Null covariance OOM fallback exhausted at per-device "
                            "batch %d.",
                            covariance_per_device,
                        )

            if not succeeded:
                raise torch.cuda.OutOfMemoryError(
                    "OFT-Null covariance collection exhausted all batch-size retries."
                )

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            collection_seconds = time.perf_counter() - collection_started

            sync_started = time.perf_counter()
            self._sync_covariance_stats()
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            sync_seconds = time.perf_counter() - sync_started
            self._post_train_covariance_recomputed = any(
                bool(self._cov_inputs[modality]) for modality in self._MODALITIES
            )

            if self._is_rank0():
                peak_allocated_gib = 0.0
                peak_reserved_gib = 0.0
                if torch.cuda.is_available():
                    peak_allocated_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
                    peak_reserved_gib = torch.cuda.max_memory_reserved() / (1024 ** 3)
                print(
                    "OFT-Null final-model covariance recompute "
                    f"{'finished' if self._post_train_covariance_recomputed else 'produced no stats'} "
                    f"after {n_batches} batch(es).",
                    flush=True,
                )
                print(
                    "OFT-Null covariance timing: "
                    f"dataloader={loader_seconds:.2f}s "
                    f"forward_and_accumulate={collection_seconds:.2f}s "
                    f"reduce_and_offload={sync_seconds:.2f}s | "
                    f"cuda_peak_allocated={peak_allocated_gib:.2f}GiB "
                    f"cuda_peak_reserved={peak_reserved_gib:.2f}GiB",
                    flush=True,
                )
            return self._post_train_covariance_recomputed
        finally:
            self._force_covariance_capture = False
            self._restore_parked_null_spaces(parked_null_spaces)
            if was_training:
                model.train()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def _register_covariance_hooks(self, model: nn.Module) -> None:
        for handle in self._hook_handles:
            handle.remove()
        self._hook_handles.clear()
        self._reset_covariance_stats()
        self._cov_module_specs.clear()
        self._covariance_aliases.clear()

        root = getattr(model, "_base_model", None) or model
        covariance_modules = {
            name: module
            for name, module in root.named_modules()
            if self._is_oftnull_module(module)
        }
        for name, module in covariance_modules.items():
            parent, separator, leaf = name.rpartition(".")
            if leaf == "up_proj":
                gate_name = f"{parent}{separator}gate_proj"
                gate_module = covariance_modules.get(gate_name)
                if (
                    gate_module is not None
                    and int(gate_module._ambient_in_features()) == int(module._ambient_in_features())
                ):
                    # LLaMA-style gate_proj and up_proj consume the same MLP
                    # input. Persist only the gate_proj covariance; OFT-Null's
                    # loader resolves up_proj to this exact shared statistic.
                    self._covariance_aliases[name] = gate_name
                    continue

            self._cov_module_specs.append((name, int(module._ambient_in_features())))
            self._hook_handles.append(module.register_forward_hook(self._make_covariance_hook(name)))

        if self._covariance_aliases and self._is_rank0():
            print(
                "OFT-Null sharing gate_proj covariance with "
                f"{len(self._covariance_aliases)} up_proj module(s).",
                flush=True,
            )

    def _covariance_device(self) -> torch.device:
        for modality in self._MODALITIES:
            for tensor in self._cov_inputs[modality].values():
                return tensor.device
        if torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        return torch.device("cpu")

    def _sync_covariance_stats(self) -> None:
        if self._cov_synced:
            return
        if not self._cov_module_specs:
            self._cov_synced = True
            return
        import torch.distributed as dist

        device = self._covariance_device()
        cov_dtype = self._covariance_dtype()
        synced_inputs: Dict[str, Dict[str, torch.Tensor]] = {
            modality: {} for modality in self._MODALITIES
        }
        synced_counts: Dict[str, Dict[str, torch.Tensor]] = {
            modality: {} for modality in self._MODALITIES
        }
        distributed = dist.is_available() and dist.is_initialized()
        keep_reduced_stats = not distributed or dist.get_rank() == 0
        # Every rank must issue collectives in the same order with the same tensor shapes.
        for name, dim in sorted(self._cov_module_specs, key=lambda x: x[0]):
            for modality in self._MODALITIES:
                cov = self._cov_inputs[modality].get(name)
                if cov is None:
                    cov = torch.zeros((dim, dim), device=device, dtype=cov_dtype)
                else:
                    cov = cov.to(device=device, dtype=cov_dtype)
                count = self._cov_counts[modality].get(name)
                if count is None:
                    count = torch.tensor(0.0, device=device, dtype=torch.float32)
                else:
                    count = count.to(device=device, dtype=torch.float32)

                if distributed:
                    # Only rank 0 writes the covariance checkpoint, so avoid
                    # broadcasting the complete multi-GB result back to every GPU.
                    dist.reduce(cov, dst=0, op=dist.ReduceOp.SUM)
                    dist.reduce(count, dst=0, op=dist.ReduceOp.SUM)
                if keep_reduced_stats and float(count.detach().cpu().item()) > 0:
                    synced_inputs[modality][name] = cov.detach().cpu()
                    synced_counts[modality][name] = count.detach().cpu()

        self._cov_inputs = synced_inputs
        self._cov_counts = synced_counts
        self._cov_synced = True

    def _load_previous_covariance(
        self,
    ) -> Dict[str, tuple[Optional[Dict[str, torch.Tensor]], Optional[Dict[str, torch.Tensor]]]]:
        prev = self._previous_task_covariance_path()
        loaded: Dict[
            str, tuple[Optional[Dict[str, torch.Tensor]], Optional[Dict[str, torch.Tensor]]]
        ] = {}
        for modality in self._MODALITIES:
            if not prev:
                loaded[modality] = (None, None)
                continue
            cov_filename, num_filename = self._covariance_filenames(modality)
            cov_path = os.path.join(prev, cov_filename)
            num_path = os.path.join(prev, num_filename)
            if os.path.isfile(cov_path) and os.path.isfile(num_path):
                loaded[modality] = (
                    load_file(cov_path, device="cpu"),
                    load_file(num_path, device="cpu"),
                )
            else:
                loaded[modality] = (None, None)
        return loaded

    @staticmethod
    def _covariance_filenames(modality: str) -> tuple[str, str]:
        return f"{modality}_covariance.safetensors", f"{modality}_num_samples.safetensors"

    def save_extra_state(self, output_dir: str, model=None) -> bool:
        save_started = time.perf_counter()
        os.makedirs(output_dir, exist_ok=True)
        has_covariance = any(
            bool(self._cov_inputs[modality]) for modality in self._MODALITIES
        )

        if has_covariance and not self._cov_synced:
            import torch.distributed as dist

            if dist.is_available() and dist.is_initialized():
                logging.info(
                    "OFT-Null covariance was not synchronized before save_extra_state; "
                    "skipping this rank-local checkpoint save. Final save will synchronize "
                    "and write covariance on rank0."
                )
                return False
            else:
                self._sync_covariance_stats()

        has_covariance = any(
            bool(self._cov_inputs[modality]) for modality in self._MODALITIES
        )
        if not has_covariance:
            return False

        previous_load_started = time.perf_counter()
        previous = self._load_previous_covariance()
        previous_load_seconds = time.perf_counter() - previous_load_started
        save_dir = self._covariance_save_path(output_dir)
        os.makedirs(save_dir, exist_ok=True)
        if os.path.abspath(save_dir) != os.path.abspath(output_dir):
            print(
                f"OFT-Null saving cumulative visual/text covariance to anchor directory: {save_dir}",
                flush=True,
            )

        merge_seconds = 0.0
        write_seconds = 0.0
        for modality in self._MODALITIES:
            merge_started = time.perf_counter()
            prev_covs, prev_nums = previous[modality]
            saved_covs: Dict[str, torch.Tensor] = {}
            saved_nums: Dict[str, torch.Tensor] = {}

            # Preserve a modality/module that is absent from the current pass.
            if prev_covs is not None and prev_nums is not None:
                for name in prev_covs.keys() & prev_nums.keys():
                    saved_covs[name] = prev_covs[name]
                    saved_nums[name] = prev_nums[name]

            for name, cov_sum in self._cov_inputs[modality].items():
                count = self._cov_counts[modality][name].float().clamp_min(1.0)
                if prev_covs is not None and prev_nums is not None and name in prev_covs and name in prev_nums:
                    old_num = prev_nums[name].float()
                    total = old_num + count
                    saved_covs[name] = (
                        (prev_covs[name].float() * old_num + cov_sum.float()) / total.clamp_min(1.0)
                    ).to(dtype=self._covariance_dtype())
                    saved_nums[name] = total
                else:
                    saved_covs[name] = (cov_sum.float() / count).to(dtype=self._covariance_dtype())
                    saved_nums[name] = count

            merge_seconds += time.perf_counter() - merge_started
            if saved_covs:
                cov_filename, num_filename = self._covariance_filenames(modality)
                write_started = time.perf_counter()
                save_file(saved_covs, os.path.join(save_dir, cov_filename))
                save_file(saved_nums, os.path.join(save_dir, num_filename))
                write_seconds += time.perf_counter() - write_started

        del previous
        if self._is_rank0():
            print(
                "OFT-Null covariance save timing: "
                f"load_previous={previous_load_seconds:.2f}s "
                f"merge_and_normalize={merge_seconds:.2f}s "
                f"safetensors_write={write_seconds:.2f}s "
                f"total={time.perf_counter() - save_started:.2f}s",
                flush=True,
            )
        return True

    def prepare_save_extra_state(self, model=None) -> bool:
        self._sync_covariance_stats()
        return any(
            bool(self._cov_inputs[modality]) for modality in self._MODALITIES
        )

    def load_extra_state(self, load_dir: str, model=None) -> bool:
        cov_dir = self._cumulative_covariance_path(load_dir)
        return all(
            os.path.isfile(os.path.join(cov_dir, filename))
            for modality in self._MODALITIES
            for filename in self._covariance_filenames(modality)
        )

    def on_input_prep(self, model: nn.Module, args: tuple, kwargs: dict, context: CLContext) -> None:
        if len(args) < 6:
            return
        self._build_modality_masks(model, args[0], args[2], args[5])

    def on_forward_start(self, model: nn.Module, context: CLContext) -> None:
        self._modality_masks = {modality: None for modality in self._MODALITIES}

    def on_forward_end(self, model: nn.Module, outputs: Any, context: CLContext) -> Any:
        return outputs

    @staticmethod
    def _optimizer_chain(optimizer: Any) -> List[Any]:
        chain: List[Any] = []
        seen: set[int] = set()
        current = optimizer
        while current is not None and id(current) not in seen:
            seen.add(id(current))
            chain.append(current)
            next_optimizer = None
            for attribute in ("optimizer", "base_optimizer", "optim"):
                candidate = getattr(current, attribute, None)
                if candidate is not None and candidate is not current:
                    next_optimizer = candidate
                    break
            current = next_optimizer
        return chain

    @classmethod
    def _clear_optimizer_state(cls, optimizer: Any, parameters: List[torch.nn.Parameter]) -> int:
        if optimizer is None or not parameters:
            return 0
        cleared = 0
        parameter_ids = {id(parameter) for parameter in parameters}
        for candidate in cls._optimizer_chain(optimizer):
            state = getattr(candidate, "state", None)
            if not isinstance(state, dict):
                continue
            for key in list(state.keys()):
                if id(key) in parameter_ids:
                    state.pop(key, None)
                    cleared += 1
        if cleared == 0:
            # ZeRO-2/3 optimizers keep Adam moments on flattened partition
            # Parameters rather than the original OFT tensors. OFT-Null freezes
            # the whole model before injecting R, so every optimizer state in
            # this method belongs to a parameter reset by the cycle; clearing
            # the underlying state is both safe and required for a true restart.
            for candidate in cls._optimizer_chain(optimizer):
                state = getattr(candidate, "state", None)
                if isinstance(state, dict) and state:
                    cleared += len(state)
                    state.clear()
                    break
        for parameter in parameters:
            parameter.grad = None
        return cleared

    @staticmethod
    def _sync_oftnull_permutations(model: nn.Module) -> None:
        import torch.distributed as dist

        if not (dist.is_available() and dist.is_initialized()):
            return
        for module in model.modules():
            permutations = getattr(module, "oft_null_permutation", None)
            inverse_permutations = getattr(module, "oft_null_permutation_inverse", None)
            if permutations is None or inverse_permutations is None:
                continue
            for adapter_name in sorted(permutations.keys()):
                dist.broadcast(permutations[adapter_name].data, src=0)
                dist.broadcast(inverse_permutations[adapter_name].data, src=0)

    def _final_merge_for_checkpoint(self, model: nn.Module) -> int:
        """Absorb the learned rotations into the base weights once per task."""
        if self._final_merge_complete:
            return 0

        merged_layers = 0
        for module in model.modules():
            merge_hook = getattr(module, "merge_and_reinitialize", None)
            if not callable(merge_hook) or not hasattr(module, "oft_null_r"):
                continue
            merge_hook(resample_permutation=False)
            merged_layers += 1

        if merged_layers == 0:
            raise RuntimeError(
                "OFT-Null final merge found no injected adapter layers; refusing to save "
                "a checkpoint that would silently discard the task update."
            )
        self._sync_oftnull_permutations(model)
        self._final_merge_complete = True
        if self._is_rank0():
            print(
                "OFT-Null final merge: "
                f"absorbed the remaining adapter rotations into {merged_layers} base layer(s); "
                "the adapter is now identity for checkpoint export.",
                flush=True,
            )
        return merged_layers

    def on_task_end(self, model: nn.Module, context: CLContext, task_id: int) -> None:
        # DeepSpeed/HF callbacks can finish at slightly different times across
        # ranks. The train entrypoint calls this from the explicit deferred
        # finalizer after ``trainer.train()`` has returned on every rank.
        self._sync_covariance_stats()

    def on_train_task_finished(
        self,
        model: nn.Module,
        context: CLContext,
        task_id: int,
        *,
        trainer: Optional[Any] = None,
    ) -> None:
        # Finalize the cumulative model before both covariance recomputation and
        # checkpoint saving.  This makes the saved merged model independent of
        # the task-specific null-space basis used by the just-finished adapter.
        self._final_merge_for_checkpoint(model)

        if self._skip_covariance_update_for_task(task_id):
            if self._is_rank0():
                print(
                    f"OFT-Null task {task_id}: covariance recomputation skipped by policy.",
                    flush=True,
                )
            return
        self._recompute_covariance_with_final_model(model, trainer)

    def finalize_after_trainer_train(
        self,
        model: nn.Module,
        context: CLContext,
        task_id: int,
        *,
        trainer: Optional[Any] = None,
    ) -> None:
        """Run OFT-Null finalization from an explicit all-rank train entrypoint."""
        self.on_train_task_finished(
            model,
            context,
            task_id,
            trainer=trainer,
        )
        self.on_task_end(model, context, task_id)
