# method/base/callback.py
from __future__ import annotations

from typing import Any, Optional

from transformers import TrainerCallback


def _unwrap_trainer_model_for_cl(model: Optional[Any]) -> Optional[Any]:
    """DeepSpeed / DDP wrap the user model in ``.module``; Trainer passes the wrapper to callbacks."""
    if model is None:
        return None
    seen: set[int] = set()
    cur = model
    for _ in range(16):
        if id(cur) in seen:
            break
        seen.add(id(cur))
        if hasattr(cur, "cl_context"):
            return cur
        inner = getattr(cur, "module", None)
        if inner is None or inner is cur:
            break
        cur = inner
    return model


class CLTrainerCallback(TrainerCallback):
    """CL hooks on the training loop; no-op when the model is not a ``CLModel``."""

    def __init__(self, model_args, model):
        self.model_args = model_args
        self.model = model
        unwrapped = _unwrap_trainer_model_for_cl(model)
        self.integration = getattr(unwrapped, "integration", None) if unwrapped is not None else None

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        """Run optional method preparation after Trainer/DeepSpeed setup and before batch one."""
        if self.integration is None:
            return
        m = _unwrap_trainer_model_for_cl(kwargs.get("model") or model or self.model)
        if m is None or not hasattr(m, "cl_context"):
            return
        hook = getattr(self.integration, "prepare_before_training", None)
        if not callable(hook):
            return
        trainer = getattr(self, "trainer", None)
        if trainer is None:
            raise RuntimeError(
                f"{type(self.integration).__name__}.prepare_before_training requires a Trainer."
            )
        hook(m, m.cl_context, trainer=trainer)
