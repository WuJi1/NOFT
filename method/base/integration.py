# method/base/integration.py
"""
Abstract integration layer between CL methods and the training stack.
"""
from abc import ABC, abstractmethod
from typing import Any, List, Optional
import torch.nn as nn
import torch

from .context import CLContext


class CLIntegration(ABC):
    """Lifecycle hooks for a continual-learning method (hooks, losses, save/load)."""

    def __init__(self, config: Any):
        self.config = config

    @property
    def peft_exclude_module_path_segments(self) -> Optional[List[str]]:
        """
        Same semantics as ``PeftConfig.exclude_module_path_segments``:
        ``None`` = LLaVA default skip list; ``[]`` = no filtering; non-empty = custom path segments.
        Set via ``exclude_module_path_segments`` in ``config/methods/<method>.py`` ``METHOD_CONFIG``.
        """
        return getattr(self.config, "exclude_module_path_segments", None)

    @abstractmethod
    def initialize_model(self, model: nn.Module) -> None:
        """After model build: register hooks, buffers, PEFT, etc."""
        pass

    @abstractmethod
    def on_input_prep(
        self,
        model: nn.Module,
        args: tuple,
        kwargs: dict,
        context: CLContext,
    ) -> None:
        """Before multimodal input prep (e.g. routing, ``task_id`` on adapters)."""
        pass

    @abstractmethod
    def on_forward_start(
        self,
        model: nn.Module,
        context: CLContext,
    ) -> None:
        """Start of forward: reset step context."""
        pass

    @abstractmethod
    def on_forward_end(
        self,
        model: nn.Module,
        outputs: Any,
        context: CLContext,
    ) -> Any:
        """End of forward: attach aux losses or adjust ``outputs``."""
        pass

    @abstractmethod
    def on_task_end(
        self,
        model: nn.Module,
        context: CLContext,
        task_id: int,
    ) -> None:
        """When a task segment finishes (freeze buffers, save stats, etc.)."""
        pass

    def save_extra_state(self, output_dir: str, model=None) -> bool:
        """
        Persist non-PEFT method state (prototypes, anchors, Gram, ...). Default: skip.

        Returns:
            Whether save ran successfully (base returns ``False``).
        """
        return False

    def load_extra_state(self, load_dir: str, model=None) -> bool:
        """
        Load method-specific state. Default: skip. ``model`` matches ``common/load_model.py`` usage.

        Returns:
            Whether load ran successfully.
        """
        return False

    def compute_total_loss(
        self,
        base_loss: torch.Tensor,
        context: CLContext,
    ) -> torch.Tensor:
        """``base_loss`` plus auxiliary terms from ``context``."""
        return base_loss + context.get_total_auxiliary_loss()
