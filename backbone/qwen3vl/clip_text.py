"""Qwen-local CLIP text tower, avoiding imports through the legacy LLaVA package."""
from __future__ import annotations

import os

import torch
import torch.nn as nn
from transformers import CLIPTextConfig, CLIPTextModel


def _pretrained_load_kwargs(path: str) -> dict:
    if path and os.path.isdir(path) and os.path.isfile(os.path.join(path, "config.json")):
        return {"local_files_only": True}
    return {}


class CLIPTextTower(nn.Module):
    """Frozen CLIP text encoder used by PRISM routing methods."""

    def __init__(self, text_tower_path: str, args, delay_load: bool = False):
        super().__init__()
        self.text_tower_name = text_tower_path
        self.select_layer = getattr(args, "mm_text_select_layer", -1)
        self.is_loaded = False
        if delay_load:
            self.cfg_only = CLIPTextConfig.from_pretrained(
                self.text_tower_name, **_pretrained_load_kwargs(self.text_tower_name)
            )
        else:
            self.load_model()

    def load_model(self) -> None:
        self.text_tower = CLIPTextModel.from_pretrained(
            self.text_tower_name, **_pretrained_load_kwargs(self.text_tower_name)
        )
        self.text_tower.requires_grad_(False)
        self.is_loaded = True

    @torch.no_grad()
    def forward(self, text_inputs, return_hidden_states: bool = False):
        outputs = self.text_tower(**text_inputs.to(self.device))
        pooled = outputs.pooler_output.to(self.dtype)
        if return_hidden_states:
            return [outputs.last_hidden_state.to(self.dtype), pooled]
        return pooled

    @property
    def dummy_feature(self):
        return torch.zeros(1, self.hidden_size, device=self.device, dtype=self.dtype)

    @property
    def dtype(self):
        return self.text_tower.dtype

    @property
    def device(self):
        return self.text_tower.device

    @property
    def config(self):
        return self.text_tower.config if self.is_loaded else self.cfg_only

    @property
    def hidden_size(self) -> int:
        return int(self.config.hidden_size)
