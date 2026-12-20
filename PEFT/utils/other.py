# Modified for the NOFT distribution based on Prism.
# Copyright 2023-present the HuggingFace Inc. team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

COMMON_LAYERS_PATTERN = ["layers", "h", "block", "blocks", "layer"]


def _get_submodules(model, key):
    """
    Parse ``named_modules`` key into ``parent, target, target_name, layer``.

    ``layer`` is the transformer block index for paths like ``*.layers.{i}.*``; ``-1`` for shallow modules (e.g. ``model.lm_head``).
    Older code used ``key.split('.')[2]`` and could **IndexError** on two-segment paths.
    """
    if not key:
        raise ValueError("_get_submodules: empty key")
    parts = key.split(".")
    target_name = parts[-1]
    parent_path = ".".join(parts[:-1])
    parent = model if not parent_path else model.get_submodule(parent_path)
    target = model.get_submodule(key)
    layer = -1
    if "layers" in parts:
        li = parts.index("layers")
        if li + 1 < len(parts):
            try:
                layer = int(parts[li + 1])
            except ValueError:
                layer = -1
    return parent, target, target_name, layer
