"""NOFT training settings shared by both backbones."""

from config.backbone.constants import EXCLUDE_FOR_LLM_ONLY_INJECTION
from config.benchmarks import BENCHMARK_TASK_NUM


TRAIN_FLAG_OVERRIDES = {
    "--method": "oftnull",
    # OFT-Null writes a validated final merged checkpoint after trainer.train().
    "--save_strategy": "no",
    "--freeze_mm_mlp_adapter": "True",
    "--mm_projector_lr": "2e-5",
    "--num_train_epochs": "1",
    "--warmup_ratio": "0.03",
    "--lr_scheduler_type": "cosine",
    "--logging_steps": "1",
    "--model_max_length": "2048",
    "--dataloader_num_workers": "4",
}

TRAIN_FLAG_OVERRIDES_BY_BACKBONE = {
    "llava": {"--learning_rate": "2e-4"},
    "qwen3vl": {"--learning_rate": "1e-4"},
}

# The reference run uses four GPUs and one micro-batch per update.
TRAIN_REFERENCE_GPUS = (0, 1, 2, 3)
TRAIN_GRADIENT_ACCUMULATION_STEPS = 1

# A host/CUDA OOM kills the distributed worker group. run.py retries the whole
# task with a halved per-device batch while increasing gradient accumulation so
# the effective global batch remains unchanged.
TRAIN_OOM_RETRY_MAX_RETRIES = 3

TRAIN_BATCH_SIZES = {
    "ucit": dict.fromkeys(range(BENCHMARK_TASK_NUM["ucit"]), 6),
    "trigap": dict.fromkeys(range(BENCHMARK_TASK_NUM["trigap"]), 8),
}

# Only LLaVA uses a larger per-GPU batch on the first task.
TRAIN_BATCH_SIZES_BY_BACKBONE = {
    "llava": {
        "ucit": {**TRAIN_BATCH_SIZES["ucit"], 0: 8},
        "trigap": {**TRAIN_BATCH_SIZES["trigap"], 0: 12},
    },
    "qwen3vl": TRAIN_BATCH_SIZES,
}


def _covariance_batches(train_batches):
    """Use twice the reference batch, independent of CLI overrides and OOM retries."""
    return {
        benchmark: {task: 2 * batch for task, batch in batches.items()}
        for benchmark, batches in train_batches.items()
    }


# The first pass is greedy. Later passes sample from the top-k candidates.
# Each pass stops refining when no swap improves the score. Set the cap to 0 to skip swaps.
GROUPING_RESTARTS = 4
GROUPING_CANDIDATE_TOPK = 2
GROUPING_MAX_SWAPS = 50

METHOD_CONFIG = {
    # Learn blockwise orthogonal transforms R through Cayley parameterization.
    # From Task1 onward they act only in the dynamically selected low-energy
    # covariance subspace.
    "module_dropout": 0.05,
    "null_thres": 0.2,
    "coft_null": False,
    "oft_eps": 6e-5,
    "block_share": False,
    "init_oft_weights": True,
    "null_space_device": "cuda",
    "max_null_space_dim": 0,
    # Task 0 groups the input coordinates. Later tasks group the retained
    # directions of the historical null space.
    # Probe a fixed fraction of each task, so the calibration budget scales with
    # its train set. The negative absolute limit leaves the fraction in control.
    "oftnull_gradient_probe_batches": -1,
    "oftnull_gradient_probe_fraction": 0.05,
    "oftnull_gradient_probe_log_interval": 25,
    # Calibration only: cap the transient XU tensors retained between forward
    # and backward. This cap does not change the training batch size.
    "oftnull_gradient_probe_micro_batch_size": 6,
    # 0 disables the safety cap. Positive values skip layers whose null-space
    # dimension would make the dense m x m statistic too large.
    "oftnull_gradient_probe_max_dimension": 0,
    "oftnull_gradient_grouping_restarts": GROUPING_RESTARTS,
    "oftnull_gradient_grouping_candidate_topk": GROUPING_CANDIDATE_TOPK,
    "oftnull_gradient_grouping_max_swaps": GROUPING_MAX_SWAPS,
    # Move one layer's affinity to its local training GPU for grouping, then
    # release it before processing the next layer. Chunked scans bound peak
    # temporary memory for large down_proj null spaces.
    "oftnull_gradient_grouping_device": "auto",
    "oftnull_gradient_grouping_scan_chunk_size": 1024,
    "oftnull_gradient_grouping_seed": 0,
    "covariance_dtype": "bf16",
    # For a continual run, every task except the final task contributes
    # covariance.  The final task has no successor that needs its null-space
    # statistic, so its covariance update is intentionally skipped.
    "skip_last_task_covariance_update": True,
    # Use the larger covariance-only micro-batch from the reference
    # run.  BF16 covariance accumulation is sensitive to the number of addmm
    # updates, so changing this independently of the reference run changes the
    # downstream null spaces even when the converged task model is unchanged.
    "post_train_covariance_batch_multiplier": 2,
    # 0 selects train_batch * multiplier. The OOM retry path still halves the
    # selected batch until a safe size is found.
    "post_train_covariance_batch_size": 0,
    "post_train_covariance_batch_size_by_task": _covariance_batches(TRAIN_BATCH_SIZES),
    # 0 = full training dataloader. Set a positive value for a faster subset pass.
    "post_train_covariance_max_batches": 0,
    "peft_target_modules": "ffn",
    # Keep cumulative visual/text covariance states under Task0's checkpoint
    # directory. Later tasks update those files in place.
    "keep_only_latest_covariance": True,
    "exclude_module_path_segments": list(EXCLUDE_FOR_LLM_ONLY_INJECTION),
}

METHOD_CONFIG_BY_BACKBONE = {
    "llava": {
        "oft_r": 32,
        "post_train_covariance_batch_size_by_task": _covariance_batches(TRAIN_BATCH_SIZES_BY_BACKBONE["llava"]),
    },
    "qwen3vl": {"oft_r": 64},
}

METHOD_CONFIG_BY_BENCHMARK = {
    "trigap": {
        "oftnull_gradient_probe_micro_batch_size": 8,
    },
}
