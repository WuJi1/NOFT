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

from dataclasses import dataclass
from enum import Enum
from typing import Optional


class PeftType(str, Enum):
    OFT_NULL = "OFT_NULL"


@dataclass
class PeftConfig:
    """Fields used when injecting NOFT into the language model."""

    base_model_name_or_path: Optional[str] = None
    peft_type: PeftType = PeftType.OFT_NULL
    task_type: Optional[str] = None
    exclude_module_path_segments: Optional[list[str]] = None
