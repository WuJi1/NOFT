"""Configure the training process after Transformers has installed its handlers."""

import logging
import os

TRAIN_LEVEL = 22
logging.addLevelName(TRAIN_LEVEL, "TRAIN")


def configure_prism_logging_from_env(default_when_unset: str = "TRAIN") -> str:
    raw = os.environ.get("PYPRISM_LOG_LEVEL") or os.environ.get(
        "PYMCIT_LOG_LEVEL", default_when_unset
    )
    level = raw.strip().upper()
    os.environ["PYPRISM_LOG_LEVEL"] = level
    root = logging.getLogger()
    root.setLevel(TRAIN_LEVEL if level == "TRAIN" else getattr(logging, level, logging.INFO))
    if level == "DEBUG":
        if not root.handlers:
            root.addHandler(logging.StreamHandler())
        for handler in root.handlers:
            handler.setLevel(logging.DEBUG)
            if handler.formatter is None:
                handler.setFormatter(logging.Formatter("%(levelname)s:%(name)s:%(message)s"))
    return level
