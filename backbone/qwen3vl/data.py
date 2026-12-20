"""Qwen3-VL supervised data path, following the official processor contract."""
from __future__ import annotations

import copy
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Sequence

import torch
from PIL import Image
from torch.utils.data import Dataset

from config.backbone.constants import IGNORE_INDEX


def _media_list(value: Any) -> list[str]:
    if not value:
        return []
    return [value] if isinstance(value, str) else list(value)


def _resolve_media_path(image_folder: str, value: str) -> str:
    path = Path(os.path.expanduser(str(value)))
    if not path.is_absolute():
        path = Path(os.path.expanduser(image_folder or "")) / path
    return str(path.resolve())


def build_qwen_messages(example: Dict[str, Any], image_folder: str) -> list[dict[str, Any]]:
    """Convert PRISM/LLaVA JSON turns to Qwen's typed chat content."""
    image_pool = [
        {"type": "image", "image": _resolve_media_path(image_folder, image)}
        for image in _media_list(example.get("image"))
    ]
    messages: list[dict[str, Any]] = []
    for turn in example["conversations"]:
        source_role = str(turn.get("from", "")).strip().lower()
        if source_role in {"human", "user"}:
            role = "user"
        elif source_role in {"gpt", "assistant"}:
            role = "assistant"
        else:
            raise ValueError(f"Unsupported conversation role: {source_role!r}")
        text = str(turn.get("value", ""))
        if role == "assistant":
            messages.append({"role": role, "content": [{"type": "text", "text": text}]})
            continue

        content: list[dict[str, Any]] = []
        for part in re.split(r"(<image>)", text):
            if part == "<image>":
                if not image_pool:
                    raise ValueError("More <image> placeholders than image files in sample")
                content.append(image_pool.pop(0))
            elif part.strip():
                content.append({"type": "text", "text": part.strip()})
        messages.append({"role": role, "content": content})

    if image_pool:
        raise ValueError(f"{len(image_pool)} image(s) are not referenced by <image> placeholders")
    return messages


def _subsequence_positions(values: list[int], marker: list[int]) -> list[int]:
    if not marker:
        return []
    width = len(marker)
    return [i for i in range(len(values) - width + 1) if values[i : i + width] == marker]


def mask_qwen_assistant_labels(input_ids: torch.Tensor, tokenizer: Any) -> torch.Tensor:
    """Mask everything except assistant spans without hard-coding vocabulary ids."""
    labels = torch.full_like(input_ids, IGNORE_INDEX)
    marker = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    end_id = tokenizer.convert_tokens_to_ids("<|im_end|>")
    for row_index, row in enumerate(input_ids.tolist()):
        for start in _subsequence_positions(row, marker):
            answer_start = start + len(marker)
            try:
                answer_end = row.index(end_id, answer_start)
            except ValueError:
                answer_end = len(row) - 1
            labels[row_index, answer_start : answer_end + 1] = input_ids[
                row_index, answer_start : answer_end + 1
            ]
    return labels


class Qwen3VLLazySupervisedDataset(Dataset):
    def __init__(self, processor: Any, data_args: Any):
        with open(data_args.data_path, "r", encoding="utf-8") as stream:
            rows = json.load(stream)
        limit = getattr(data_args, "max_train_samples", None)
        if limit is None and bool(getattr(data_args, "use_sub_dataset", False)):
            limit = 50
        self.list_data_dict = rows if limit is None else rows[: int(limit)]
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.data_args = data_args

    def __len__(self) -> int:
        return len(self.list_data_dict)

    @property
    def lengths(self) -> list[int]:
        return [
            sum(len(turn["value"].split()) for turn in row["conversations"])
            + (128 if row.get("image") else 0)
            for row in self.list_data_dict
        ]

    @property
    def modality_lengths(self) -> list[int]:
        result = []
        for row in self.list_data_dict:
            length = sum(len(turn["value"].split()) for turn in row["conversations"])
            result.append(length if row.get("image") else -length)
        return result

    def __getitem__(self, index: int) -> Dict[str, Any]:
        raw = self.list_data_dict[index]
        messages = build_qwen_messages(raw, self.data_args.image_folder)
        encoded = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            return_tensors="pt",
        )
        encoded = dict(encoded)
        if isinstance(encoded["input_ids"], list):
            encoded["input_ids"] = torch.tensor(encoded["input_ids"], dtype=torch.long).unsqueeze(0)
        encoded["labels"] = mask_qwen_assistant_labels(encoded["input_ids"], self.tokenizer)
        routing_processor = getattr(self.data_args, "routing_image_processor", None)
        image_names = _media_list(raw.get("image"))
        if routing_processor is not None:
            if image_names:
                # Keep the auxiliary CLIP input separate from Qwen's packed pixels.
                routing_image = Image.open(
                    _resolve_media_path(self.data_args.image_folder, image_names[0])
                ).convert("RGB")
                encoded["images"] = routing_processor.preprocess(
                    routing_image, return_tensors="pt"
                )["pixel_values"][0]
            else:
                crop = routing_processor.crop_size
                encoded["images"] = torch.zeros(3, crop["height"], crop["width"])
        encoded["cl_raw_example"] = copy.deepcopy(raw)
        return encoded


@dataclass
class Qwen3VLDataCollator:
    tokenizer: Any

    def __call__(self, instances: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        input_ids = [instance["input_ids"].squeeze(0) for instance in instances]
        labels = [instance["labels"].squeeze(0) for instance in instances]
        input_ids = torch.nn.utils.rnn.pad_sequence(
            input_ids, batch_first=True, padding_value=self.tokenizer.pad_token_id
        )[:, : self.tokenizer.model_max_length]
        labels = torch.nn.utils.rnn.pad_sequence(
            labels, batch_first=True, padding_value=IGNORE_INDEX
        )[:, : self.tokenizer.model_max_length]
        batch: Dict[str, Any] = {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": input_ids.ne(self.tokenizer.pad_token_id),
            "cl_raw_example": [instance.get("cl_raw_example") for instance in instances],
        }
        if any("mm_token_type_ids" in instance for instance in instances):
            mm_types = [
                instance.get("mm_token_type_ids", torch.zeros_like(instance["input_ids"]))
                .squeeze(0)
                for instance in instances
            ]
            batch["mm_token_type_ids"] = torch.nn.utils.rnn.pad_sequence(
                mm_types, batch_first=True, padding_value=0
            )[:, : self.tokenizer.model_max_length]
        routing_images = [instance["images"] for instance in instances if "images" in instance]
        if routing_images:
            batch["images"] = torch.stack(routing_images)
        for value_key, grid_key in (
            ("pixel_values", "image_grid_thw"),
            ("pixel_values_videos", "video_grid_thw"),
        ):
            values = [instance[value_key] for instance in instances if instance.get(value_key) is not None]
            grids = [instance[grid_key] for instance in instances if instance.get(grid_key) is not None]
            batch[value_key] = torch.cat(values, dim=0) if values else None
            batch[grid_key] = torch.cat(grids, dim=0) if grids else None
        return batch


def make_qwen3vl_supervised_data_module(processor: Any, data_args: Any) -> Dict[str, Any]:
    dataset = Qwen3VLLazySupervisedDataset(processor, data_args)
    return {
        "train_dataset": dataset,
        "eval_dataset": None,
        "data_collator": Qwen3VLDataCollator(processor.tokenizer),
    }
