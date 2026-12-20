"""Thin PRISM compatibility subclass around Hugging Face Qwen3-VL."""
from __future__ import annotations

from functools import lru_cache
from typing import Any


def require_qwen3vl_transformers():
    """Return the native HF class with a focused dependency error."""
    try:
        from transformers import Qwen3VLForConditionalGeneration
    except ImportError as exc:
        try:
            import transformers

            version = getattr(transformers, "__version__", "unknown")
        except Exception:
            version = "not installed"
        raise ImportError(
            "Qwen3-VL requires a Transformers build that provides "
            "Qwen3VLForConditionalGeneration. "
            f"Found transformers={version}. Install requirements/qwen3vl.txt in "
            "the dedicated Qwen3-VL environment."
        ) from exc
    return Qwen3VLForConditionalGeneration


@lru_cache(maxsize=1)
def get_qwen3vl_model_class():
    """Build the subclass lazily so legacy backbone imports need no new HF version."""
    base_class = require_qwen3vl_transformers()

    class PrismQwen3VLForConditionalGeneration(base_class):
        """Native Qwen3-VL plus the small interface used by PRISM CL methods."""

        def __init__(self, config):
            super().__init__(config)
            self.tokenizer = None
            self.clip_tokenizer = None
            self.processor = None

            text_path = getattr(config, "mm_text_tower", None)
            if text_path:
                from .clip_text import CLIPTextTower

                self.text_tower = CLIPTextTower(text_path, args=config, delay_load=True)

            routing_path = getattr(config, "routing_vision_tower", None)
            if routing_path:
                from backbone.shared.multimodal_encoder import RoutingVisionTower

                self.routing_vision_tower = RoutingVisionTower(routing_path, delay_load=True)

        def get_model(self):
            # LLaVA exposes its multimodal meta-model through get_model().  For
            # the native Qwen class the required modules live on the outer model.
            return self

        def get_vision_tower(self):
            visual = getattr(self, "visual", None)
            if visual is None:
                visual = getattr(getattr(self, "model", None), "visual", None)
            if visual is not None and not hasattr(visual, "is_loaded"):
                visual.is_loaded = True
            return visual

        def get_text_tower(self):
            tower = getattr(self, "text_tower", None)
            return tower[0] if isinstance(tower, list) else tower

        def get_routing_vision_tower(self):
            tower = getattr(self, "routing_vision_tower", None)
            return tower[0] if isinstance(tower, list) else tower

        def initialize_vision_modules(self, model_args, fsdp=None) -> None:
            # The Qwen checkpoint already contains the visual encoder + merger.
            self.config.mm_vision_tower = getattr(
                model_args, "vision_tower", getattr(self.config, "_name_or_path", None)
            )

        def initialize_text_modules(self, model_args, fsdp=None) -> None:
            text_path = getattr(model_args, "text_tower", None)
            if text_path and self.get_text_tower() is None:
                from .clip_text import CLIPTextTower

                tower = CLIPTextTower(text_path, args=model_args, delay_load=False)
                self.text_tower = [tower] if fsdp else tower
            elif self.get_text_tower() is not None and not getattr(
                self.get_text_tower(), "is_loaded", True
            ):
                self.get_text_tower().load_model()

        def initialize_routing_vision_modules(self, model_args, fsdp=None) -> None:
            routing_path = getattr(model_args, "routing_vision_tower", None)
            if not routing_path:
                self.routing_vision_tower = None
                return
            tower = self.get_routing_vision_tower()
            if tower is None:
                from backbone.shared.multimodal_encoder import RoutingVisionTower

                tower = RoutingVisionTower(routing_path, delay_load=False)
                self.routing_vision_tower = [tower] if fsdp else tower
            elif not getattr(tower, "is_loaded", True):
                tower.load_model()
            self.config.routing_vision_tower = routing_path

        def initialize_vision_tokenizer(self, model_args, tokenizer) -> None:
            # Qwen special vision tokens are part of the released tokenizer.
            return

        def set_tokenizer(self, tokenizer) -> None:
            self.tokenizer = tokenizer

        def set_clip_tokenizer(self, tokenizer) -> None:
            self.clip_tokenizer = tokenizer

        def set_processor(self, processor: Any) -> None:
            self.processor = processor
            visual = self.get_vision_tower()
            if visual is not None:
                # Qwen chat templating and image token expansion share a processor.
                visual.image_processor = processor

        def set_cur_task(self, cur_task: int, task_num: int | None = None) -> None:
            """Match the task-context interface exposed by the legacy backbones."""
            self.cur_task = int(cur_task)
            if task_num is not None:
                self.task_num = int(task_num)

    PrismQwen3VLForConditionalGeneration.__name__ = "PrismQwen3VLForConditionalGeneration"
    PrismQwen3VLForConditionalGeneration.__qualname__ = "PrismQwen3VLForConditionalGeneration"
    return PrismQwen3VLForConditionalGeneration
