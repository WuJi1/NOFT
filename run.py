#!/usr/bin/env python3
"""Train NOFT, run inference or score existing predictions."""
from __future__ import annotations

import argparse
import os
import re
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from config.backbone.registry import (
    get_checkpoint_suffix,
    get_paths,
    get_train_backbone_flags,
    resolve_backbone_id,
    train_precision_cli_args,
)
from config.benchmarks import BENCHMARKS, BENCHMARK_TASK_NUM
from config.methods import oftnull
from config.paths.common import ROOT, local_path, task_checkpoint
from config.run_config import TRAIN_PRECISION

OUTPUT_ROOT = Path(local_path("NOFT_OUTPUT_DIR", "output"))


def _read_log_since(log_file: Path, offset: int) -> str:
    """Read only one subprocess attempt from an append-only training log."""

    try:
        with open(log_file, "rb") as stream:
            stream.seek(max(0, int(offset)))
            return stream.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def _failure_looks_like_oom(return_code: int, attempt_log: str) -> bool:
    """Recognize catchable CUDA OOMs and host-OOM SIGKILL launcher reports."""

    lowered = str(attempt_log or "").lower()
    markers = (
        "torch.outofmemoryerror",
        "cuda out of memory",
        "out of memory",
        "oom-kill",
        "oom killer",
    )
    if any(marker in lowered for marker in markers):
        return True
    # MAGMA 2.6.x aborts instead of raising torch.OutOfMemoryError when its
    # batched-linear-algebra pointer workspace cannot be allocated. Match the
    # exact assertion rather than treating every SIGABRT as an OOM.
    if (
        "magma_queue::setup_ptrarray" in lowered
        and "ptrarray__ != null" in lowered
    ):
        return True
    launcher_codes = re.findall(r"(?:return code\s*=|returncode:)\s*(-?\d+)", lowered)
    if launcher_codes:
        # DeepSpeed may SIGKILL healthy sibling ranks after a different rank
        # raises a normal exception. Its final reported worker is the cause.
        return int(launcher_codes[-1]) == -9
    # A process directly killed by the kernel reaches Python as -SIGKILL. A
    # POSIX shell commonly maps the same signal to 128 + SIGKILL = 137.
    return int(return_code) in {-9, 137}


def _next_oom_batch_size(
    current_batch: int,
    *,
    target_global_batch: int,
    num_gpus: int,
) -> tuple[int, int] | None:
    """Halve micro-batch while preserving the exact effective global batch."""

    current_batch = int(current_batch)
    target_global_batch = int(target_global_batch)
    num_gpus = max(1, int(num_gpus))
    if current_batch <= 1:
        return None
    for candidate in range(max(1, current_batch // 2), 0, -1):
        actual_batch = candidate * num_gpus
        if target_global_batch % actual_batch == 0:
            return candidate, target_global_batch // actual_batch
    return None


def _check_noft_history(previous: str, suffix: str) -> None:
    """Later tasks need four cumulative tensors stored alongside Task0."""
    anchor = Path(previous).parent / f"Task0{suffix}"
    missing = []
    for modality in ("visual", "text"):
        for kind in ("covariance", "num_samples"):
            path = anchor / f"{modality}_{kind}.safetensors"
            if not path.is_file() or path.stat().st_size == 0:
                missing.append(path.name)
    if missing:
        raise FileNotFoundError(
            f"Incomplete NOFT history in {anchor}: {', '.join(missing)}. "
            "Restore the cumulative statistics from the previous training stage."
        )


def _build_train_command(
    task: dict,
    *,
    gpus: str,
    port: int,
    paths: dict,
    batch_size: int,
    gradient_accumulation_steps: int,
    benchmark: str,
    backbone: str,
    train_precision: str,
    max_train_samples: int | None = None,
) -> list[str]:
    bm = benchmark
    task_num = BENCHMARK_TASK_NUM[bm]
    backbone_id = resolve_backbone_id(backbone)
    bb_flags = get_train_backbone_flags(backbone_id)

    train_entry = (
        "backbone/qwen3vl/train_mem.py"
        if backbone_id == "qwen3vl"
        else "backbone/shared/train/train_mem.py"
    )
    eval_strategy_flag = (
        "--eval_strategy" if backbone_id == "qwen3vl" else "--evaluation_strategy"
    )

    cmd = [
        str(Path(sys.executable).parent / "deepspeed"),
        f"--include=localhost:{gpus}",
        f"--master_port={port}",
        train_entry,
        "--deepspeed",
        paths["DEEPSPEED_CONFIG"],
        "--backbone",
        backbone_id,
        "--benchmark",
        bm,
        "--task_num",
        str(int(task_num)),
        "--model_name_or_path",
        paths["BASE_MODEL_PATH"],
        "--version",
        bb_flags.get("version", "v1"),
        "--data_path",
        str(task["train_data_path"]),
        "--image_folder",
        task["image_folder"],
        "--vision_tower",
        paths["VISION_TOWER_PATH"],
        "--routing_vision_tower",
        paths["ROUTING_VISION_TOWER_PATH"],
        "--text_tower",
        paths["CLIP_PATH"],
        "--cur_task",
        str(task["cur_task"]),
        "--mm_projector_type",
        bb_flags.get("mm_projector_type", "mlp2x_gelu"),
        "--mm_vision_select_layer",
        bb_flags.get("mm_vision_select_layer", "-2"),
        "--mm_use_im_start_end",
        bb_flags.get("mm_use_im_start_end", "False"),
        "--mm_use_im_patch_token",
        bb_flags.get("mm_use_im_patch_token", "False"),
        "--image_aspect_ratio",
        bb_flags.get("image_aspect_ratio", "pad"),
        "--group_by_modality_length",
        "True",
        *train_precision_cli_args(precision=train_precision),
        "--output_dir",
        str(task["output_dir"]),
        "--per_device_train_batch_size",
        str(int(batch_size)),
        "--gradient_accumulation_steps",
        str(int(gradient_accumulation_steps)),
        eval_strategy_flag,
        "no",
        "--weight_decay",
        "0.",
        "--tf32",
        "True",
        "--gradient_checkpointing",
        "True",
        "--lazy_preprocess",
        "True",
        "--report_to",
        "none",
    ]

    if backbone_id == "qwen3vl":
        from config.backbone.qwen3vl import MAX_PIXELS, MIN_PIXELS

        cmd.extend(
            [
                "--min_pixels",
                bb_flags.get("min_pixels", str(MIN_PIXELS)),
                "--max_pixels",
                bb_flags.get("max_pixels", str(MAX_PIXELS)),
            ]
        )

    if task.get("previous_task"):
        cmd.extend(["--previous_task_model_path", task["previous_task"]])
    elif backbone_id == "llava":
        cmd.extend(["--pretrain_mm_mlp_adapter", paths["PRETRAIN_MM_PROJECTOR"]])
    if max_train_samples is not None:
        cmd.extend(["--max_train_samples", str(max_train_samples)])
    flags = {**oftnull.TRAIN_FLAG_OVERRIDES, **oftnull.TRAIN_FLAG_OVERRIDES_BY_BACKBONE[backbone_id]}
    for flag, value in flags.items():
        cmd.extend([flag, str(value)])
    return cmd


def _training_tasks(benchmark: str, backbone: str, task_ids: list[int], paths: dict) -> list[dict]:
    tasks = BENCHMARKS[benchmark]
    if any(i < 0 or i >= len(tasks) for i in task_ids):
        raise ValueError(f"Task IDs for {benchmark} must be in 0..{len(tasks) - 1}.")
    if any(b != a + 1 for a, b in zip(task_ids, task_ids[1:])):
        raise ValueError("Specify consecutive tasks in increasing order.")
    suffix = get_checkpoint_suffix(backbone)
    root = paths["CHECKPOINT_DIR"]
    return [
        dict(
            tasks[i],
            output_dir=str(task_checkpoint(root, benchmark, i, suffix)),
            previous_task=str(task_checkpoint(root, benchmark, i - 1, suffix)) if i else None,
        )
        for i in task_ids
    ]


def _check_inputs(paths: dict, tasks: list[dict], backbone: str) -> None:
    files = {Path(paths[key]) / "config.json" for key in ("BASE_MODEL_PATH", "CLIP_PATH")}
    files.add(Path(paths["DEEPSPEED_CONFIG"]))
    if backbone == "llava" and tasks[0]["cur_task"] == 0:
        files.add(Path(paths["PRETRAIN_MM_PROJECTOR"]))
    files.update(Path(task["train_data_path"]) for task in tasks)
    folders = {Path(task["image_folder"]) for task in tasks}
    missing = [p for p in files if not p.is_file()] + [p for p in folders if not p.is_dir()]
    if missing:
        raise FileNotFoundError("Missing training inputs:\n" + "\n".join(map(str, sorted(missing))))
    _check_previous_task(tasks[0], backbone)


def _check_previous_task(task: dict, backbone: str) -> None:
    previous = task["previous_task"]
    if previous:
        merged = Path(previous) / "merged_model" / "config.json"
        weights = ("model.safetensors", "model.safetensors.index.json",
                   "pytorch_model.bin", "pytorch_model.bin.index.json")
        if not merged.is_file() or not any((merged.parent / name).is_file() for name in weights):
            raise FileNotFoundError(f"Missing previous merged model at {merged.parent}")
        _check_noft_history(previous, get_checkpoint_suffix(backbone))


def _train_task(args: argparse.Namespace, task: dict, paths: dict) -> int:
    task_id = task["cur_task"]
    reference_batch = oftnull.TRAIN_BATCH_SIZES_BY_BACKBONE[args.backbone][args.benchmark][task_id]
    batch_size = args.batch_size or reference_batch
    num_gpus = len(args.gpus.split(","))
    accumulation = args.accumulation
    if accumulation is None:
        target = (reference_batch * len(oftnull.TRAIN_REFERENCE_GPUS)
                  * oftnull.TRAIN_GRADIENT_ACCUMULATION_STEPS)
        accumulation, remainder = divmod(target, batch_size * num_gpus)
        if remainder:
            # Respect custom device counts and batch sizes even when no integer
            # accumulation factor can reproduce the reference global batch.
            accumulation = oftnull.TRAIN_GRADIENT_ACCUMULATION_STEPS
            print(
                f"Global batch {target} is not divisible by {num_gpus} GPUs × "
                f"{batch_size} examples. Using global batch {batch_size * num_gpus * accumulation}. "
                "Set --batch-size and --accumulation to override.",
                file=sys.stderr,
            )
    global_batch = batch_size * num_gpus * accumulation
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    log = (OUTPUT_ROOT / args.backbone / "train" / args.benchmark / "oftnull"
           / f"task{task_id:02d}" / f"run_{stamp}.txt")
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(filter(None, (str(ROOT), env.get("PYTHONPATH"))))
    env["PYPRISM_LOG_LEVEL"] = "TRAIN"
    env["USE_TF"] = "0"
    for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        if not env.get(key, "").isdigit():
            env[key] = env.get("OMP_NUM_THREADS", "8") if key == "MKL_NUM_THREADS" else "8"

    retries = oftnull.TRAIN_OOM_RETRY_MAX_RETRIES
    for attempt in range(retries + 1):
        cmd = _build_train_command(
            task, gpus=args.gpus, port=args.port + attempt, paths=paths,
            batch_size=batch_size, gradient_accumulation_steps=accumulation,
            benchmark=args.benchmark, backbone=args.backbone,
            train_precision=args.train_precision, max_train_samples=args.max_train_samples,
        )
        cmd.extend(["--seed", str(args.seed)])
        if args.max_steps is not None:
            cmd.extend(["--max_steps", str(args.max_steps)])
        if args.dry_run:
            print(shlex.join(cmd))
            return 0

        log.parent.mkdir(parents=True, exist_ok=True)
        print(f"Task {task_id} ({task['name']})  global batch {global_batch}  log {log}", flush=True)
        with log.open("a", encoding="utf-8") as stream:
            stream.write(shlex.join(cmd) + "\n")
            stream.flush()
            offset = stream.tell()
            rc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT).returncode
        if not rc:
            return 0
        batch = _next_oom_batch_size(batch_size, target_global_batch=global_batch, num_gpus=num_gpus)
        if attempt == retries or batch is None or not _failure_looks_like_oom(rc, _read_log_since(log, offset)):
            print(f"Task {task_id} failed. See {log}", file=sys.stderr)
            return rc
        batch_size, accumulation = batch
        print(f"Retrying with per-device batch {batch_size} and accumulation {accumulation}", flush=True)
    raise RuntimeError("Invalid retry count")


def main(argv: list[str] | None = None) -> int:
    from backbone.shared.eval.launcher import add_evaluation_commands, run_evaluation

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    add_evaluation_commands(commands)
    train = commands.add_parser("train", help="Train NOFT")
    train.add_argument("tasks", type=int, nargs="+", help="Consecutive zero-based task IDs")
    train.add_argument("--backbone", choices=("llava", "qwen3vl"), default=resolve_backbone_id())
    train.add_argument("--benchmark", choices=tuple(BENCHMARKS), default="ucit")
    train.add_argument("--method", choices=("noft", "oftnull"), default="noft", help=argparse.SUPPRESS)
    train.add_argument("--gpus", default=",".join(map(str, oftnull.TRAIN_REFERENCE_GPUS)),
                       help="Comma-separated local GPU IDs (default 0,1,2,3)")
    train.add_argument("--port", type=int, default=29602)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--train-precision", choices=("bf16", "fp16"), default=TRAIN_PRECISION)
    train.add_argument("--batch-size", type=int, help="Override the per-device training batch size")
    train.add_argument("--accumulation", type=int,
                       help="Micro-batches per update (defaults to matching the task's four-GPU global batch when possible)")
    train.add_argument("--max-train-samples", type=int)
    train.add_argument("--max-steps", type=int)
    mode = train.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="Check training paths and any required history")
    mode.add_argument("--dry-run", action="store_true", help="Print commands without loading models or writing logs")
    args = parser.parse_args(argv)
    if args.command != "train":
        try:
            return run_evaluation(args)
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
    if not re.fullmatch(r"[0-9]+(,[0-9]+)*", args.gpus):
        train.error("--gpus expects a comma-separated list such as 0,1")
    for limit in (args.batch_size, args.accumulation, args.max_train_samples, args.max_steps):
        if limit is not None and limit < 1:
            train.error("Batch size, accumulation, and sample and step limits must be positive.")
    paths = get_paths(args.backbone)
    try:
        tasks = _training_tasks(args.benchmark, args.backbone, args.tasks, paths)
        if not args.dry_run:
            _check_inputs(paths, tasks, args.backbone)
        if args.check:
            print(f"Training paths OK for {args.backbone} on {args.benchmark} ({len(tasks)} tasks)")
            return 0
        for task in tasks:
            if not args.dry_run and task is not tasks[0]:
                _check_previous_task(task, args.backbone)
            result = _train_task(args, task, paths)
            if result:
                return result
    except (ValueError, OSError) as exc:
        train.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
