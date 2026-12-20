import ast
import logging
import os
import torch
import transformers
from contextlib import contextmanager
from typing import Iterator, Optional

from backbone.shared.multimodal.data_processor import smart_tokenizer_and_embedding_resize
from backbone.shared.multimodal import conversation as conversation_lib
from config.backbone.registry import (
    import_mllm_model_class,
    resolve_backbone_id,
)
from config.backbone.qwen3vl import MAX_PIXELS as QWEN3VL_MAX_PIXELS
from config.backbone.qwen3vl import MIN_PIXELS as QWEN3VL_MIN_PIXELS
from config.backbone.qwen3vl import processor_resolution_kwargs


_HF_CHECKPOINT_LOAD_LOGGER = "transformers.modeling_utils"


def _count_keys_in_hf_load_message(msg: str) -> int | None:
    """Parse ``: ['k1', 'k2', ...]`` from a transformers checkpoint load log line."""
    marker = ": ["
    idx = msg.find(marker)
    if idx == -1:
        return None
    end = msg.find("\n-", idx)
    if end == -1:
        end = len(msg)
    list_str = msg[idx + 2 : end].strip()
    try:
        keys = ast.literal_eval(list_str)
    except (SyntaxError, ValueError):
        return None
    return len(keys) if isinstance(keys, list) else None


@contextmanager
def quiet_hf_checkpoint_load_messages(*, context: str = "") -> Iterator[None]:
    """
    Replace verbose transformers ``from_pretrained`` unused/missing-key dumps with one line.

    Filters checkpoint load messages from the ``transformers`` log tree (handlers live on
    the library root logger, so we attach filters there and on ``modeling_utils``).
    """
    unused_count: int | None = None
    missing_count: int | None = None
    shape_mismatch = False
    saw_unused = False
    saw_missing = False

    class _HFLoadFilter(logging.Filter):
        def filter(self, record: logging.LogRecord) -> bool:
            nonlocal unused_count, missing_count, shape_mismatch, saw_unused, saw_missing
            msg = record.getMessage()
            if "were not used when initializing" in msg:
                saw_unused = True
                unused_count = _count_keys_in_hf_load_message(msg)
                return False
            if "were not initialized from the model checkpoint" in msg:
                saw_missing = True
                if "shapes did not match" in msg:
                    shape_mismatch = True
                else:
                    missing_count = _count_keys_in_hf_load_message(msg)
                return False
            return True

    filt = _HFLoadFilter()
    loggers = [
        logging.getLogger("transformers"),
        logging.getLogger(_HF_CHECKPOINT_LOAD_LOGGER),
    ]
    for log in loggers:
        log.addFilter(filt)
    try:
        yield
    finally:
        for log in loggers:
            log.removeFilter(filt)
        parts: list[str] = []
        if saw_unused:
            if unused_count is not None and unused_count > 0:
                parts.append(f"{unused_count} unused checkpoint weight(s) skipped")
            else:
                parts.append("some unused checkpoint weights skipped")
        if saw_missing:
            if shape_mismatch:
                parts.append("shape-mismatched weights newly initialized")
            elif missing_count is not None and missing_count > 0:
                parts.append(f"{missing_count} weight(s) newly initialized")
            else:
                parts.append("some weights newly initialized")
        if parts:
            suffix = f" ({context})" if context else ""
            print(f"[load] {'; '.join(parts)}.{suffix}", flush=True)


def _apply_local_tower_paths_to_config(
    config,
    *,
    vision_tower: Optional[str] = None,
    routing_vision_tower: Optional[str] = None,
    text_tower: Optional[str] = None,
) -> None:
    """Override Hub ids in a saved config with local CLI paths (before model __init__)."""
    if vision_tower:
        setattr(config, "mm_vision_tower", vision_tower)
    if routing_vision_tower:
        setattr(config, "routing_vision_tower", routing_vision_tower)
    if text_tower:
        setattr(config, "mm_text_tower", text_tower)
        if not hasattr(config, "mm_text_select_layer"):
            setattr(config, "mm_text_select_layer", -1)


def load_pretrained_model(
    model_name_or_path,
    training_args,
    load_options,
    has_vision=False,
    backbone_id: Optional[str] = None,
    vision_tower: Optional[str] = None,
    routing_vision_tower: Optional[str] = None,
    text_tower: Optional[str] = None,
):
    bid = resolve_backbone_id(backbone_id)
    ModelClass = import_mllm_model_class(bid)
    model_load_args = dict(load_options)
    if bid == "qwen3vl" and not model_load_args:
        model_load_args["torch_dtype"] = (
            torch.bfloat16
            if training_args.bf16
            else torch.float16
            if training_args.fp16
            else torch.float32
        )
    # A local checkpoint directory can have any name. The backbone registry
    # selects the model class for both base weights and merged task weights.
    if has_vision:
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(
            model_name_or_path,
            cache_dir=training_args.cache_dir,
        )
        _apply_local_tower_paths_to_config(
            config,
            vision_tower=vision_tower,
            routing_vision_tower=routing_vision_tower,
            text_tower=text_tower,
        )
        with quiet_hf_checkpoint_load_messages(context=model_name_or_path):
            model = ModelClass.from_pretrained(
                model_name_or_path,
                config=config,
                cache_dir=training_args.cache_dir,
                **model_load_args,
            )
    else:
        model = transformers.LlamaForCausalLM.from_pretrained(
            model_name_or_path,
            cache_dir=training_args.cache_dir,
            **load_options
        )
    model.config.use_cache = False
    return model


def load_tokenizer(model_name_or_path, training_args):
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_name_or_path,
        cache_dir=training_args.cache_dir,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        use_fast=True,
    )
    return tokenizer


def setup_tokenizer(tokenizer, model, version):
    if version == "v0":
        if tokenizer.pad_token is None:
            smart_tokenizer_and_embedding_resize(
                special_tokens_dict=dict(pad_token="[PAD]"),
                tokenizer=tokenizer,
                model=model,
            )
    elif version == "v0.5":
        tokenizer.pad_token = tokenizer.unk_token
    else:
        tokenizer.pad_token = tokenizer.unk_token
        if version in conversation_lib.conv_templates:
            conversation_lib.default_conversation = conversation_lib.conv_templates[version]
        else:
            conversation_lib.default_conversation = conversation_lib.conv_templates["vicuna_v1"]


def load_clip_tokenizer(text_tower_path, training_args):
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        text_tower_path,
        cache_dir=training_args.cache_dir,
        model_max_length=training_args.model_max_length,
        padding_side="right",
        use_fast=True,
    )
    return tokenizer


def initialize_multimodal_modules(model, model_args, training_args, data_args, tokenizer):
    model.get_model().initialize_vision_modules(model_args=model_args, fsdp=training_args.fsdp)
    vision_tower = model.get_vision_tower()
    vision_tower.to(dtype=torch.bfloat16 if training_args.bf16 else torch.float16, device=training_args.device)

    model.get_model().initialize_text_modules(model_args=model_args, fsdp=training_args.fsdp)
    text_tower = model.get_text_tower()
    if text_tower is not None:
        text_tower.to(dtype=torch.bfloat16 if training_args.bf16 else torch.float16, device=training_args.device)

    model.get_model().initialize_routing_vision_modules(model_args=model_args, fsdp=training_args.fsdp)
    routing_tower = model.get_model().get_routing_vision_tower()
    if routing_tower is not None:
        routing_tower.to(dtype=torch.bfloat16 if training_args.bf16 else torch.float16, device=training_args.device)

    data_args.image_processor = vision_tower.image_processor
    data_args.is_multimodal = True

    model.config.image_aspect_ratio = data_args.image_aspect_ratio
    model.config.tokenizer_padding_side = tokenizer.padding_side
    model.config.tokenizer_model_max_length = tokenizer.model_max_length

    model.config.tune_mm_mlp_adapter = training_args.tune_mm_mlp_adapter = model_args.tune_mm_mlp_adapter
    model.config.freeze_mm_mlp_adapter = training_args.freeze_mm_mlp_adapter

    if model_args.tune_mm_mlp_adapter:
        model.requires_grad_(False)
        for p in model.get_model().mm_projector.parameters():
            p.requires_grad = True
    if training_args.freeze_mm_mlp_adapter:
        for p in model.get_model().mm_projector.parameters():
            p.requires_grad = False

    model.config.mm_use_im_start_end = data_args.mm_use_im_start_end = model_args.mm_use_im_start_end
    model.config.mm_projector_lr = training_args.mm_projector_lr
    training_args.use_im_start_end = model_args.mm_use_im_start_end
    model.config.mm_use_im_patch_token = model_args.mm_use_im_patch_token
    model.initialize_vision_tokenizer(model_args, tokenizer=tokenizer)

    return model, data_args


def initialize_qwen3vl_modules(model, model_args, training_args, data_args):
    """Initialize native Qwen processor plus PRISM's optional routing towers."""
    from transformers import AutoProcessor

    processor_source = model_args.model_name_or_path
    if os.path.isdir(processor_source) and not all(
        os.path.isfile(os.path.join(processor_source, filename))
        for filename in ("preprocessor_config.json", "video_preprocessor_config.json")
    ):
        # OFT-Null incremental training may load weights from a merged checkpoint.
        # Older merged checkpoints contain the Qwen model/tokenizer but not the
        # processor metadata, so retain the original model as a safe fallback.
        for candidate in (
            getattr(model_args, "_qwen_processor_name_or_path", None),
            getattr(model_args, "vision_tower", None),
        ):
            if not candidate:
                continue
            if not os.path.isdir(candidate) or all(
                os.path.isfile(os.path.join(candidate, filename))
                for filename in ("preprocessor_config.json", "video_preprocessor_config.json")
            ):
                processor_source = candidate
                break

    processor = AutoProcessor.from_pretrained(
        processor_source,
        cache_dir=training_args.cache_dir,
        **processor_resolution_kwargs(
            getattr(data_args, "min_pixels", QWEN3VL_MIN_PIXELS),
            getattr(data_args, "max_pixels", QWEN3VL_MAX_PIXELS),
        ),
    )
    tokenizer = processor.tokenizer
    tokenizer.model_max_length = training_args.model_max_length
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model.initialize_vision_modules(model_args, fsdp=training_args.fsdp)
    model.initialize_text_modules(model_args, fsdp=training_args.fsdp)
    text_tower = model.get_text_tower()
    if text_tower is not None:
        text_tower.to(
            dtype=torch.bfloat16 if training_args.bf16 else torch.float16,
            device=training_args.device,
        )
    model.initialize_routing_vision_modules(model_args, fsdp=training_args.fsdp)
    routing_tower = model.get_routing_vision_tower()
    if routing_tower is not None:
        routing_tower.to(
            dtype=torch.bfloat16 if training_args.bf16 else torch.float16,
            device=training_args.device,
        )
        data_args.routing_image_processor = routing_tower.image_processor

    model.set_processor(processor)
    model.set_tokenizer(tokenizer)
    model.config.use_cache = False
    data_args.processor = processor
    data_args.image_processor = processor
    data_args.is_multimodal = True
    data_args.backbone = "qwen3vl"
    model.config.tokenizer_padding_side = tokenizer.padding_side
    model.config.tokenizer_model_max_length = tokenizer.model_max_length
    return model, tokenizer, data_args


def apply_mm_projector_trainability(model, training_args) -> None:
    """
    Apply ``mm_projector`` ``requires_grad`` after CL integration may freeze the full model.

    - ``tune_mm_mlp_adapter``: train projector only (LLaVA projector-tuning mode).
    - ``freeze_mm_mlp_adapter``: freeze projector (default for most CL methods via ``run.py``).
    - otherwise: projector parameters are trainable (use with ``--mm_projector_lr``).
    """
    inner = getattr(model, "_base_model", model)
    get_model = getattr(inner, "get_model", None)
    if get_model is None:
        return
    meta = get_model()
    projector = getattr(meta, "mm_projector", None)
    if projector is None:
        return

    tune_only = bool(getattr(training_args, "tune_mm_mlp_adapter", False))
    freeze = bool(getattr(training_args, "freeze_mm_mlp_adapter", False))

    if tune_only:
        for _, p in model.named_parameters():
            p.requires_grad = False
        for p in projector.parameters():
            p.requires_grad = True
    elif freeze:
        for p in projector.parameters():
            p.requires_grad = False
    else:
        for p in projector.parameters():
            p.requires_grad = True


def setup_gradient_checkpointing(model, training_args):
    if training_args.gradient_checkpointing:
        if hasattr(model, "enable_input_require_grads"):
            model.enable_input_require_grads()
        else:
            def make_inputs_require_grad(module, input, output):
                output.requires_grad_(True)
            model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)
    return model
