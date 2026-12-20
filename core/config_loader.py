"""Training arguments and defaults shared by the NOFT backbones."""

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Optional

import transformers

from config.backbone.qwen3vl import MAX_PIXELS as QWEN3VL_MAX_PIXELS
from config.backbone.qwen3vl import MIN_PIXELS as QWEN3VL_MIN_PIXELS
from config.backbone.registry import resolve_backbone_id


def merge_method_config_into(
    obj: Any,
    method: Optional[str] = None,
    benchmark: Optional[str] = None,
    backbone: Optional[str] = None,
) -> None:
    """Apply NOFT defaults and benchmark overrides, preserving explicit arguments."""
    from config.methods import oftnull

    selected = (method or getattr(obj, "method", None) or "oftnull").strip().lower()
    if selected not in ("noft", "oftnull"):
        raise ValueError(f"Unsupported method {selected!r}. Use --method noft.")
    obj.method = "oftnull"

    bid = resolve_backbone_id(backbone or getattr(obj, "backbone", None))
    bm = (benchmark or getattr(obj, "benchmark", None) or "").strip().lower()
    defaults = dict(oftnull.METHOD_CONFIG)
    defaults.update(getattr(oftnull, "METHOD_CONFIG_BY_BACKBONE", {}).get(bid, {}))
    defaults.update(oftnull.METHOD_CONFIG_BY_BENCHMARK.get(bm, {}))
    for name, value in defaults.items():
        if name != "task_num" and getattr(obj, name, None) is None:
            setattr(obj, name, deepcopy(value))


def merge_benchmark_task_num_into(obj: Any, benchmark: Optional[str] = None) -> None:
    """Fill the task count from the benchmark unless explicitly supplied."""
    if getattr(obj, "task_num", None) is not None:
        return
    from config.benchmarks import BENCHMARK_TASK_NUM

    bm = (benchmark or getattr(obj, "benchmark", None) or "").strip().lower()
    if bm in BENCHMARK_TASK_NUM:
        obj.task_num = int(BENCHMARK_TASK_NUM[bm])


@dataclass
class ModelArguments:
    model_name_or_path: Optional[str] = None
    previous_task_model_path: Optional[str] = None
    version: str = "v0"
    freeze_backbone: bool = False
    tune_mm_mlp_adapter: bool = False
    vision_tower: Optional[str] = None
    routing_vision_tower: Optional[str] = None
    text_tower: Optional[str] = None
    backbone: Optional[str] = None
    mm_vision_select_layer: int = -1
    mm_text_select_layer: int = -1
    cur_task: int = 0
    pretrain_mm_mlp_adapter: Optional[str] = None
    mm_projector_type: str = "linear"
    mm_use_im_start_end: bool = False
    mm_use_im_patch_token: bool = True
    mm_vision_select_feature: str = "patch"
    benchmark: Optional[str] = None
    task_num: Optional[int] = None
    method: str = "oftnull"
    exclude_module_path_segments: Optional[list[str]] = None
    peft_target_modules: Optional[str] = None


@dataclass
class DataArguments:
    data_path: Optional[str] = None
    use_sub_dataset: bool = False
    max_train_samples: Optional[int] = None
    lazy_preprocess: bool = False
    is_multimodal: bool = False
    image_folder: Optional[str] = None
    image_aspect_ratio: str = "square"
    min_pixels: int = QWEN3VL_MIN_PIXELS
    max_pixels: int = QWEN3VL_MAX_PIXELS


@dataclass
class TrainingArguments(transformers.TrainingArguments):
    cache_dir: Optional[str] = None
    optim: str = "adamw_torch"
    remove_unused_columns: bool = False
    freeze_mm_mlp_adapter: bool = False
    model_max_length: int = 512
    mm_projector_lr: Optional[float] = None
    group_by_modality_length: bool = False


def load_config():
    """Parse the command generated for one training task."""
    parser = transformers.HfArgumentParser((ModelArguments, DataArguments, TrainingArguments))
    return parser.parse_args_into_dataclasses()
