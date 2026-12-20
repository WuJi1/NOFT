from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from backbone.qwen3vl.data import Qwen3VLDataCollator, build_qwen_messages, mask_qwen_assistant_labels
from backbone.shared.model_loading import initialize_qwen3vl_modules, load_pretrained_model
from config.backbone.registry import (
    get_train_backbone_flags,
    get_checkpoint_suffix,
    get_num_hidden_layers,
    normalize_backbone_id,
)
from config.backbone.qwen3vl import MAX_PIXELS, MIN_PIXELS
from core.config_loader import DataArguments


class _Tokenizer:
    pad_token_id = 0
    model_max_length = 32

    def encode(self, text, add_special_tokens=False):
        assert text == "<|im_start|>assistant\n"
        return [10, 11, 12]

    def convert_tokens_to_ids(self, text):
        assert text == "<|im_end|>"
        return 13


def test_qwen3vl_registry():
    assert normalize_backbone_id("qwen3vl") == "qwen3vl"
    assert get_checkpoint_suffix("qwen3vl") == "_qwen3vl"
    assert get_num_hidden_layers("qwen3vl") == 36


def test_qwen3vl_resolution_defaults_have_one_source_of_truth():
    flags = get_train_backbone_flags("qwen3vl")
    assert MIN_PIXELS == 16 * 32 * 32
    assert MAX_PIXELS == 576 * 32 * 32
    assert int(flags["min_pixels"]) == MIN_PIXELS
    assert int(flags["max_pixels"]) == MAX_PIXELS
    assert DataArguments.__dataclass_fields__["min_pixels"].default == MIN_PIXELS
    assert DataArguments.__dataclass_fields__["max_pixels"].default == MAX_PIXELS


def test_multimodal_loader_respects_backbone_with_an_arbitrary_directory():
    args = SimpleNamespace(cache_dir=None, bf16=True)
    for backbone in ("llava", "qwen3vl"):
        with patch("backbone.shared.model_loading.import_mllm_model_class") as get_class, \
             patch("transformers.AutoConfig.from_pretrained") as get_config:
            model = load_pretrained_model(
                "merged_model", args, {}, has_vision=True, backbone_id=backbone, vision_tower="vision"
            )
        get_class.assert_called_once_with(backbone)
        assert model is get_class.return_value.from_pretrained.return_value
        assert get_config.return_value.mm_vision_tower == "vision"
        assert model.config.use_cache is False


def test_training_restores_processor_from_base_for_merged_checkpoint(tmp_path):
    base = tmp_path / "base"
    merged = tmp_path / "merged_model"
    base.mkdir()
    merged.mkdir()
    for name in ("preprocessor_config.json", "video_preprocessor_config.json"):
        (base / name).write_text("{}")
    model = Mock()
    model.get_text_tower.return_value = None
    model.get_routing_vision_tower.return_value = None
    model_args = SimpleNamespace(
        model_name_or_path=str(merged), _qwen_processor_name_or_path=str(base)
    )
    training_args = SimpleNamespace(cache_dir=None, model_max_length=2048, fsdp=[])
    with patch("transformers.AutoProcessor.from_pretrained") as load_processor:
        _, tokenizer, data = initialize_qwen3vl_modules(
            model, model_args, training_args, SimpleNamespace()
        )
    load_processor.assert_called_once_with(
        str(base), cache_dir=None, min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS
    )
    assert data.processor is load_processor.return_value
    assert tokenizer.padding_side == "right"
    assert tokenizer.model_max_length == 2048


def test_qwen_message_conversion_and_dynamic_batch_contract(tmp_path):
    messages = build_qwen_messages(
        {
            "image": "image.jpg",
            "conversations": [
                {"from": "human", "value": "<image>\nWhat is shown?"},
                {"from": "gpt", "value": "A test image."},
            ],
        },
        str(tmp_path),
    )
    assert messages[0]["content"][0]["type"] == "image"
    assert messages[1]["role"] == "assistant"

    tokenizer = _Tokenizer()
    ids = torch.tensor([[1, 10, 11, 12, 7, 8, 13, 2]])
    assert mask_qwen_assistant_labels(ids, tokenizer).tolist() == [
        [-100, -100, -100, -100, 7, 8, 13, -100]
    ]

    instances = [
        {
            "input_ids": torch.tensor([[1, 2]]),
            "labels": torch.tensor([[-100, 2]]),
            "pixel_values": torch.ones(2, 3),
            "image_grid_thw": torch.tensor([[1, 1, 2]]),
            "images": torch.ones(3, 4, 4),
            "cl_raw_example": {"image": "first.jpg"},
        },
        {
            "input_ids": torch.tensor([[1]]),
            "labels": torch.tensor([[-100]]),
            "pixel_values": torch.ones(1, 3),
            "image_grid_thw": torch.tensor([[1, 1, 1]]),
            "images": torch.zeros(3, 4, 4),
            "cl_raw_example": {"image": "second.jpg"},
        },
    ]
    batch = Qwen3VLDataCollator(tokenizer)(instances)
    assert batch["input_ids"].shape == (2, 2)
    assert batch["pixel_values"].shape == (3, 3)
    assert batch["image_grid_thw"].shape == (2, 3)
    assert batch["images"].shape == (2, 3, 4, 4)
    assert batch["cl_raw_example"] == [item["cl_raw_example"] for item in instances]
