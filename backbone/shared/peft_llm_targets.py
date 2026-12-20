"""Select linear projections in the feed-forward layers of the language model."""
from typing import Any

import torch.nn as nn

from PEFT.utils.llava_peft_scope import should_skip_peft_path


def collect_peft_target_linear_suffixes(model: nn.Module, method_config: Any) -> list[str]:
    root = getattr(model, "_base_model", None) or model
    exclusions = getattr(method_config, "exclude_module_path_segments", None)
    targets = getattr(method_config, "peft_target_modules", None) or "ffn"
    if targets != "ffn":
        raise ValueError("NOFT expects peft_target_modules=ffn.")
    found = {
        name.rsplit(".", 1)[-1]
        for name, module in root.named_modules()
        if isinstance(module, nn.Linear) and not should_skip_peft_path(name, exclusions)
    }
    selected = sorted(found & {"gate_proj", "up_proj", "down_proj"})
    if not selected:
        raise ValueError("No feed-forward projections found in the language model.")
    return selected
