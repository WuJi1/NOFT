"""Local paths for NOFT. Relative overrides resolve from the project root."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def local_path(variable: str, default: str) -> str:
    value = Path(os.environ.get(variable) or default).expanduser()
    return str((ROOT / value).resolve())


CHECKPOINT_DIR = local_path("NOFT_CHECKPOINT_DIR", "checkpoints")
# The experiment scripts use NOFT_RESULT_DIR. Keep the earlier release alias.
RESULTS_DIR = local_path("NOFT_RESULT_DIR", os.environ.get("NOFT_RESULTS_DIR") or "results")
DEEPSPEED_CONFIG = local_path("NOFT_DEEPSPEED_CONFIG", "config/deepspeed/zero2.json")
CLIP_PATH = local_path("NOFT_CLIP_PATH", "models/clip-vit-large-patch14-336")


def task_checkpoint(root, benchmark, task_id, suffix):
    folder = "UCIT" if benchmark == "ucit" else benchmark
    return Path(root) / folder / "oftnull" / f"Task{task_id}{suffix}"


def resolve_merged_model_path(checkpoint_path: str | None) -> str | None:
    if not checkpoint_path:
        return None
    root = os.path.expanduser(str(checkpoint_path).strip())
    merged = os.path.join(root, "merged_model")
    root_manifest = os.path.join(root, "oftnull_checkpoint.json")
    merged_manifest = os.path.join(merged, "oftnull_merged_manifest.json")
    if os.path.isfile(root_manifest) and not os.path.isfile(merged_manifest):
        return None
    weight_files = (
        "model.safetensors",
        "model.safetensors.index.json",
        "pytorch_model.bin",
        "pytorch_model.bin.index.json",
    )
    if (
        os.path.isdir(merged)
        and os.path.isfile(os.path.join(merged, "config.json"))
        and any(os.path.isfile(os.path.join(merged, filename)) for filename in weight_files)
    ):
        return merged
    return None
