"""Export NOFT task checkpoints and cumulative covariance statistics."""

import json
import logging
import os

import torch


def _unwrap_for_checkpoint_save(model, trainer):
    """Retrieve the CLModel from the trainer or a distributed wrapper."""
    wrapped = getattr(trainer, "model", None)
    if wrapped is None:
        wrapped = model
    while hasattr(wrapped, "module"):
        wrapped = wrapped.module
    return wrapped


def _find_attached_processor(model):
    """Find an optional multimodal processor through CL/PEFT wrappers."""
    seen = set()
    queue = [model]
    while queue:
        current = queue.pop(0)
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        processor = getattr(current, "processor", None)
        if processor is not None and hasattr(processor, "save_pretrained"):
            return processor
        for attr in ("_base_model", "base_model", "model"):
            child = getattr(current, attr, None)
            if child is not None and child is not current:
                queue.append(child)
    return None


def _save_oftnull_merged_model(save_model, core_model, output_dir: str) -> bool:
    """Remove identity adapters after the task-end merge and export the full model."""
    integration = core_model._integration
    cfg = integration.config
    if not integration._final_merge_complete:
        raise RuntimeError("Run NOFT task-end finalization before exporting merged_model.")
    merge_and_unload = getattr(save_model, "merge_and_unload", None)
    if not callable(merge_and_unload):
        raise RuntimeError("OFT-Null save target does not provide merge_and_unload().")

    merged_dir = os.path.join(output_dir, "merged_model")
    os.makedirs(merged_dir, exist_ok=True)
    attached_processor = _find_attached_processor(core_model)
    merged_model = merge_and_unload()
    merged_model.save_pretrained(
        merged_dir,
        safe_serialization=True,
        max_shard_size="5GB",
    )

    if not any(
        name.startswith("model") and name.endswith(".safetensors")
        for name in os.listdir(merged_dir)
    ):
        raise RuntimeError(f"NOFT did not save model weights in {merged_dir}.")

    is_qwen3vl = (
        str(getattr(getattr(merged_model, "config", None), "model_type", "")).lower()
        == "qwen3_vl"
    )
    processor = attached_processor or _find_attached_processor(merged_model)
    if is_qwen3vl:
        if processor is None:
            raise RuntimeError(
                "Qwen3-VL OFT-Null merged checkpoint has no attached processor to save."
            )
        # AutoProcessor is required to reconstruct Qwen's image/video inputs.
        # Save it beside the merged weights so the checkpoint is self-contained.
        processor.save_pretrained(merged_dir)
    else:
        tokenizer = getattr(merged_model, "tokenizer", None)
        if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
            tokenizer.save_pretrained(merged_dir)

    manifest = {
        "format": "oftnull_final_merged_model",
        "version": 1,
        "cur_task": int(getattr(cfg, "cur_task", 0) or 0),
        "covariance_location": "Task0 sibling checkpoint",
    }
    with open(os.path.join(merged_dir, "oftnull_merged_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")

    root_manifest = dict(manifest)
    root_manifest["merged_model"] = "merged_model"
    with open(os.path.join(output_dir, "oftnull_checkpoint.json"), "w", encoding="utf-8") as f:
        json.dump(root_manifest, f, indent=2, sort_keys=True)
        f.write("\n")

    logging.info("NOFT merged model saved to %s", merged_dir)
    return True


def save_model(model, training_args, trainer=None, save_extra_state: bool = True):
    """Synchronize covariance on all ranks and write the checkpoint on global rank 0."""
    core_model = _unwrap_for_checkpoint_save(model, trainer)
    peft_model = core_model._base_model
    integration = core_model._integration
    if not getattr(peft_model, "peft_config", None):
        raise RuntimeError("NOFT checkpointing requires the local PEFT wrapper.")
    if not integration._final_merge_complete:
        raise RuntimeError("Run NOFT task-end finalization before saving the checkpoint.")

    update_covariance = save_extra_state and not integration._skip_covariance_update_for_task()
    if update_covariance:
        # The synchronization hook uses collectives. Every rank must enter it.
        integration.prepare_save_extra_state(model=core_model)

    if torch.distributed.is_available() and torch.distributed.is_initialized():
        is_main = torch.distributed.get_rank() == 0
    else:
        is_main = getattr(training_args, "local_rank", None) in (None, -1, 0)
    if not is_main:
        return

    output_dir = training_args.output_dir
    os.makedirs(output_dir, exist_ok=True)
    peft_model.config.save_pretrained(output_dir)
    processor = _find_attached_processor(core_model)
    if processor is not None:
        processor.save_pretrained(output_dir)

    if update_covariance:
        if not integration.save_extra_state(output_dir, model=core_model):
            raise RuntimeError(f"NOFT failed to save cumulative statistics for {output_dir}.")
    _save_oftnull_merged_model(peft_model, core_model, output_dir)
