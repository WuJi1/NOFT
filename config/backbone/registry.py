"""Backbone registry: resolve active backbone, paths, and checkpoint naming."""
from __future__ import annotations

import os
from functools import lru_cache
from types import ModuleType

_SUPPORTED = ("llava", "qwen3vl")
_DEFAULT = "llava"


def normalize_backbone_id(value: str | None) -> str:
    bid = (value or _DEFAULT).strip().lower()
    if bid not in _SUPPORTED:
        raise ValueError(f"Unknown backbone {bid!r}; supported: {list(_SUPPORTED)}")
    return bid


@lru_cache(maxsize=8)
def _load_backbone_module(backbone_id: str) -> ModuleType:
    bid = normalize_backbone_id(backbone_id)
    return __import__(f"config.backbone.{bid}", fromlist=["*"])


@lru_cache(maxsize=8)
def _load_paths_module(backbone_id: str) -> ModuleType:
    bid = normalize_backbone_id(backbone_id)
    return __import__(f"config.paths.{bid}_paths", fromlist=["*"])


def resolve_backbone_id(cli: str | None = None) -> str:
    """Priority: CLI > env PRISM_BACKBONE > config/run_config.BACKBONE_DEFAULT > llava."""
    if cli is not None and str(cli).strip():
        return normalize_backbone_id(cli)
    env = os.environ.get("PRISM_BACKBONE", "").strip()
    if env:
        return normalize_backbone_id(env)
    try:
        from config import run_config  # type: ignore

        return normalize_backbone_id(getattr(run_config, "BACKBONE_DEFAULT", _DEFAULT))
    except Exception:
        return _DEFAULT


def get_backbone_config(backbone_id: str | None = None) -> ModuleType:
    return _load_backbone_module(resolve_backbone_id(backbone_id))


def get_paths(backbone_id: str | None = None) -> dict[str, str]:
    bid = resolve_backbone_id(backbone_id)
    mod = _load_paths_module(bid)
    keys = (
        "BASE_MODEL_PATH",
        "VISION_TOWER_PATH",
        "ROUTING_VISION_TOWER_PATH",
        "CLIP_PATH",
        "PRETRAIN_MM_PROJECTOR",
        "CHECKPOINT_DIR",
        "DEEPSPEED_CONFIG",
    )
    out: dict[str, str] = {}
    for key in keys:
        val = getattr(mod, key, None)
        if val is not None:
            out[key] = str(val)
    out.setdefault("VISION_TOWER_PATH", out.get("CLIP_PATH", ""))
    out.setdefault("ROUTING_VISION_TOWER_PATH", out.get("CLIP_PATH", ""))
    return out


def train_precision_cli_args(*, precision: str) -> list[str]:
    if precision not in ("bf16", "fp16"):
        raise ValueError(f"Unsupported training precision {precision!r}.")
    return [f"--{precision}", "True"]


def get_checkpoint_suffix(backbone_id: str | None = None) -> str:
    cfg = get_backbone_config(backbone_id)
    return str(getattr(cfg, "CHECKPOINT_SUFFIX", "_llava"))


def get_train_backbone_flags(backbone_id: str | None = None) -> dict[str, str]:
    cfg = get_backbone_config(backbone_id)
    flags = getattr(cfg, "TRAIN_BACKBONE_FLAGS", None)
    return dict(flags) if isinstance(flags, dict) else {}


def get_num_hidden_layers(backbone_id: str | None = None) -> int:
    cfg = get_backbone_config(backbone_id)
    return int(getattr(cfg, "NUM_HIDDEN_LAYERS", 32))


def import_mllm_model_class(backbone_id: str | None = None):
    bid = resolve_backbone_id(backbone_id)
    if bid == "qwen3vl":
        from backbone.qwen3vl import get_qwen3vl_model_class

        return get_qwen3vl_model_class()
    from backbone.llava.model import LlavaLlamaForCausalLM

    return LlavaLlamaForCausalLM
