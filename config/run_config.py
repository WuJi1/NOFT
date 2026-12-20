"""Defaults for run.py. Explicit command-line arguments take precedence."""
BACKBONE_DEFAULT = "llava"
TRAIN_PRECISION = "bf16"

# Use the highest requested task ID as the checkpoint unless the CLI overrides it.
INFER_DEFAULTS = {
    "benchmark": "ucit",
    "method": "oftnull",
    "gpus": "0,1",
    "batch_size": 1,
    "cpu_threads": 4,
    "temperature": 0.0,
    "use_sub_dataset": False,
}
