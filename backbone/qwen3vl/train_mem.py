"""Qwen3-VL training entrypoint for the Transformers 4.57 environment."""

import os

# PRISM training is PyTorch-only.  In the dedicated Qwen environment this must
# be set before importing Transformers/Trainer, otherwise an unrelated Keras 3
# installation is imported and aborts startup.
os.environ.setdefault("USE_TF", "0")

from backbone.shared.train.train import train


if __name__ == "__main__":
    train()
