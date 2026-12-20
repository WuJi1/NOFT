"""Initialize a NOFT model for a single continual-learning task."""

import os
from typing import Any

import torch

from backbone.shared.model_loading import (
    apply_mm_projector_trainability,
    initialize_multimodal_modules,
    initialize_qwen3vl_modules,
    load_clip_tokenizer,
    load_pretrained_model,
    load_tokenizer,
    setup_gradient_checkpointing,
    setup_tokenizer,
)
from config.backbone.registry import resolve_backbone_id
from config.paths.common import resolve_merged_model_path as _resolve_oftnull_merged_model_path
from method.base.cl_model import CLModel
from method.custom.oftnull.integration import OftnullIntegration
from utils.rank import is_local_main_process

from .config_loader import merge_benchmark_task_num_into, merge_method_config_into


def _train_log(*args, **kwargs) -> None:
    """Log only on local main process (LOCAL_RANK 0 or unset)."""
    if is_local_main_process():
        print(*args, **kwargs)


def _resolve_train_cuda_device(training_args) -> torch.device:
    """Map distributed processes to local GPUs or use the default CUDA device."""
    rank = getattr(training_args, "local_rank", None)
    if rank is None:
        env = os.environ.get("LOCAL_RANK", "-1")
        try:
            rank = int(env)
        except ValueError:
            rank = -1
    else:
        rank = int(rank)
    if rank < 0:
        return torch.device("cuda")
    return torch.device(f"cuda:{rank}")


def _set_train_cuda_device(training_args, *, reason: str = "") -> torch.device:
    """Set this process' CUDA device early, before model/adapters allocate tensors."""
    device = _resolve_train_cuda_device(training_args)
    if device.type == "cuda" and torch.cuda.is_available():
        if device.index is not None:
            torch.cuda.set_device(device)
        torch.cuda.empty_cache()
        suffix = f" ({reason})" if reason else ""
        _train_log(
            f"Using train CUDA device {device} before model initialization"
            f"{suffix}; local_rank={getattr(training_args, 'local_rank', None)}"
        )
    return device


def _move_model_to_train_device(model: Any, training_args) -> Any:
    """Place the full model on the current rank's GPU."""
    device = _set_train_cuda_device(training_args, reason="final model move")
    _train_log(
        f"Moving model to {device} (training_args.local_rank={getattr(training_args, 'local_rank', None)})"
    )
    return model.to(device)


def _prepare_task_checkpoint(model_args, integration: OftnullIntegration) -> None:
    """Resolve merged weights while keeping the task root for covariance lookup."""
    previous = model_args.previous_task_model_path
    if model_args.cur_task == 0:
        if previous:
            raise ValueError("Task 0 starts from the base model. Omit --previous_task_model_path.")
        return
    if not previous:
        raise ValueError("Tasks after task 0 require --previous_task_model_path.")
    previous = os.path.expanduser(str(previous).strip())
    merged = _resolve_oftnull_merged_model_path(previous)
    if merged is None:
        raise FileNotFoundError(f"Missing or incomplete NOFT merged_model under {previous}.")
    if not integration.load_extra_state(previous):
        raise FileNotFoundError(
            f"Missing visual or text covariance or sample counts for {previous}. "
            "Keep the cumulative statistics in the task 0 checkpoint."
        )
    model_args.previous_task_model_path = previous
    model_args.model_name_or_path = merged
    model_args.pretrain_mm_mlp_adapter = None
    _train_log(f"Loading the previous task's merged weights from {merged}")


def load_model_for_train(model_args, data_args, training_args):
    """Load the task weights and initialize a fresh NOFT adapter."""
    _set_train_cuda_device(training_args, reason="model initialization")
    merge_method_config_into(model_args)
    merge_benchmark_task_num_into(model_args)
    if not model_args.model_name_or_path:
        raise ValueError("Provide --model_name_or_path for the base model.")
    if model_args.task_num is None:
        raise ValueError("Provide --benchmark ucit, --benchmark trigap or --task_num.")
    if not 0 <= model_args.cur_task < model_args.task_num:
        raise ValueError(f"--cur_task must be between 0 and {model_args.task_num - 1}.")

    backbone_id = resolve_backbone_id(model_args.backbone)
    model_args.backbone = data_args.backbone = backbone_id
    if backbone_id == "qwen3vl":
        # Keep a processor fallback for checkpoints that lack processor metadata.
        model_args._qwen_processor_name_or_path = model_args.model_name_or_path

    integration = OftnullIntegration(model_args)
    _prepare_task_checkpoint(model_args, integration)
    model = load_pretrained_model(
        model_args.model_name_or_path,
        training_args,
        {},
        model_args.vision_tower is not None,
        backbone_id=backbone_id,
        vision_tower=model_args.vision_tower,
        routing_vision_tower=model_args.routing_vision_tower,
        text_tower=model_args.text_tower,
    )
    if model_args.freeze_backbone:
        model.model.requires_grad_(False)
    model = setup_gradient_checkpointing(model, training_args)

    if backbone_id == "qwen3vl":
        model, tokenizer, data_args = initialize_qwen3vl_modules(
            model, model_args, training_args, data_args
        )
        # Keep the native visual encoder and merger outside the language adapter.
        exclusions = list(model_args.exclude_module_path_segments or [])
        for segment in (
            "visual",
            "vision_tower",
            "routing_vision_tower",
            "text_tower",
            "mm_projector",
            "vision_resampler",
        ):
            if segment not in exclusions:
                exclusions.append(segment)
        model_args.exclude_module_path_segments = exclusions
    else:
        tokenizer = load_tokenizer(model_args.model_name_or_path, training_args)
        setup_tokenizer(tokenizer, model, model_args.version)
        if model_args.vision_tower is not None:
            model, data_args = initialize_multimodal_modules(
                model, model_args, training_args, data_args, tokenizer
            )

    if model_args.text_tower is not None:
        model.set_clip_tokenizer(load_clip_tokenizer(model_args.text_tower, training_args))
    model.set_tokenizer(tokenizer)
    if hasattr(model, "set_cur_task"):
        model.set_cur_task(model_args.cur_task, model_args.task_num)

    model = CLModel(model, integration)
    apply_mm_projector_trainability(model, training_args)
    model = _move_model_to_train_device(model, training_args)
    model.train()
    return model, tokenizer, data_args
