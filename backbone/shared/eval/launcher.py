"""CLI and task selection for NOFT evaluation. Scoring never loads model weights."""
from __future__ import annotations

import argparse
import math
import os
import shutil
from importlib.util import find_spec
from pathlib import Path

from config.backbone.registry import get_backbone_config, get_checkpoint_suffix, get_paths, resolve_backbone_id
from config.benchmarks import BENCHMARKS
from config.paths.common import RESULTS_DIR, resolve_merged_model_path, task_checkpoint
from config.run_config import INFER_DEFAULTS


def add_evaluation_commands(commands):
    infer = commands.add_parser("infer", help="Generate answers from a merged checkpoint and score them")
    score = commands.add_parser("eval", help="Score JSONL predictions without loading a model")
    for parser in (infer, score):
        parser.add_argument("tasks", type=int, nargs="+", help="Zero-based evaluation task IDs")
        parser.add_argument("--benchmark", choices=tuple(BENCHMARKS), default=INFER_DEFAULTS["benchmark"])
        parser.add_argument("--backbone", choices=("llava", "qwen3vl"), default=resolve_backbone_id())
        parser.add_argument("--method", choices=("noft", "oftnull"), default=INFER_DEFAULTS["method"],
                            help="Both names use the NOFT checkpoint directory (oftnull)")
        parser.add_argument("--checkpoint-task", type=int, help="Training task ID (default: highest requested ID)")
        parser.add_argument("--stage", help="Result subdirectory, e.g. diagonal or last. Does not select weights.")
        parser.add_argument("--use-sub-dataset", action=argparse.BooleanOptionalAction,
                            default=INFER_DEFAULTS["use_sub_dataset"], help="Read precomputed evaluation subsets")
        parser.add_argument("--output-dir", type=Path, help="Override the output folder for one task")
        mode = parser.add_mutually_exclusive_group()
        mode.add_argument("--check", action="store_true", help="Check paths without loading a model")
        mode.add_argument("--dry-run", action="store_true", help="Show inputs and outputs without writing files")
    infer.add_argument("--gpus", default=INFER_DEFAULTS["gpus"], help="Comma-separated visible GPU IDs")
    infer.add_argument("--batch-size", type=int, default=INFER_DEFAULTS["batch_size"], help="Questions per GPU")
    infer.add_argument("--cpu-threads", type=int, default=INFER_DEFAULTS["cpu_threads"], help="CPU threads per GPU")
    infer.add_argument("--temperature", type=float, default=INFER_DEFAULTS["temperature"], help="0 for greedy decoding")
    infer.add_argument("--conv-mode", help="Conversation template (defaults to the backbone's template)")
    infer.add_argument("--model-path", type=Path, help="Custom task directory or its merged_model folder")
    score.add_argument("--result-file", type=Path, help="Existing predictions for a single evaluation task")


def _gpu_ids(value):
    parts = [part.strip() for part in value.split(",")]
    if not all(p.isdecimal() for p in parts):
        raise ValueError("--gpus expects a comma-separated list such as 0,1")
    ids = [int(p) for p in parts]
    if len(set(ids)) != len(ids):
        raise ValueError("Specify each GPU only once.")
    return ids


def _result_stage(args, checkpoint_id, task_count):
    """Keep diagonal and final results apart, including when scoring saved predictions."""
    if args.stage is not None:
        stage = args.stage.strip()
        if not stage or stage in (".", "..") or Path(stage).name != stage:
            raise ValueError("--stage must be a single directory name.")
        return stage
    if getattr(args, "model_path", None) and args.checkpoint_task is None:
        # A custom checkpoint may belong to a different task than the test set.
        path = args.model_path.expanduser().resolve()
        stage = path.parent.name if path.name == "merged_model" else path.name
    elif args.tasks == [checkpoint_id]:
        stage = "diagonal"
    elif checkpoint_id == task_count - 1:
        stage = "last"
    else:
        stage = f"Task{checkpoint_id}"
    return stage + "_sub" if args.use_sub_dataset else stage


def _evaluation_task(task, args):
    if not args.use_sub_dataset:
        return task
    suffix = "_sub" if args.benchmark == "ucit" else "_sub10pct"
    task = task.copy()
    for key in ("test_data_path", "eval_annotation_path"):
        path = Path(task[key])
        task[key] = str(path.with_name(path.stem + suffix + path.suffix))
    return task


def _score(job):
    from .eval_unified import main

    # Names match Prism's EVAL_TASK_MAP, including ImageNet-R -> imagenetr.
    main([
        job["name"].lower().replace("-", ""),
        "--annotation-file", job["eval_annotation_path"],
        "--result-file", str(job["predictions"]),
        "--output-dir", str(job["output"]),
    ])


def _check_dependencies(generate, jobs):
    packages = ["shortuuid"] if generate else []
    captions = any(job["name"] in ("Vizcap", "Flickr30k") for job in jobs)
    if captions:
        packages.extend(["pycocotools", "pycocoevalcap"])
    missing = [name for name in packages if find_spec(name) is None]
    if missing:
        raise ValueError(f"Missing {', '.join(missing)}. Run python -m pip install -r requirements/eval.txt")
    if captions and not shutil.which("java"):
        raise ValueError("Caption scoring needs Java on PATH. See docs/installation.md.")


def run_evaluation(args):
    generate = args.command == "infer"
    tasks = BENCHMARKS[args.benchmark]
    checkpoint_id = max(args.tasks) if args.checkpoint_task is None else args.checkpoint_task
    if any(i < 0 or i >= len(tasks) for i in [checkpoint_id, *args.tasks]):
        raise ValueError(f"Task IDs for {args.benchmark} must be in 0..{len(tasks) - 1}.")
    if len(set(args.tasks)) != len(args.tasks):
        raise ValueError("Specify each evaluation task only once.")
    result = getattr(args, "result_file", None)
    if len(args.tasks) > 1 and (result or args.output_dir):
        raise ValueError("--result-file and --output-dir apply to a single task.")

    paths = get_paths(args.backbone)
    files = []
    label = _result_stage(args, checkpoint_id, len(tasks))
    if generate:
        gpus = _gpu_ids(args.gpus)
        if args.batch_size < 1 or args.cpu_threads < 1:
            raise ValueError("--batch-size and --cpu-threads must be positive.")
        if args.temperature < 0 or not math.isfinite(args.temperature):
            raise ValueError("--temperature must be finite and nonnegative.")
        args.conv_mode = args.conv_mode or get_backbone_config(args.backbone).DEFAULT_CONV_MODE
        if args.backbone == "llava":
            from backbone.shared.multimodal.conversation import conv_templates
            if args.conv_mode not in conv_templates:
                raise ValueError(f"Unknown LLaVA conversation template: {args.conv_mode}")
        elif args.conv_mode != "qwen3vl":
            raise ValueError("Qwen3-VL uses --conv-mode qwen3vl.")
        checkpoint = args.model_path or task_checkpoint(
            paths["CHECKPOINT_DIR"], args.benchmark, checkpoint_id, get_checkpoint_suffix(args.backbone)
        )
        checkpoint = checkpoint.expanduser().resolve()
        if checkpoint.name == "merged_model":
            checkpoint = checkpoint.parent
        print(f"Checkpoint: {checkpoint / 'merged_model'}")
        print(f"Inference: {args.backbone} {args.benchmark} {args.method} stage={label} "
              f"gpus={args.gpus} batch_size={args.batch_size} cpu_threads={args.cpu_threads} "
              f"temperature={args.temperature:g} conv_mode={args.conv_mode}")
        if args.backbone == "llava":
            files.append(Path(paths["CLIP_PATH"]) / "config.json")

    jobs = []
    for task_id in args.tasks:
        task = _evaluation_task(tasks[task_id], args)
        root = Path(RESULTS_DIR) / args.backbone / args.benchmark / "oftnull" / task["name"]
        output = root / label
        if not generate and not (args.stage or result or args.output_dir or args.use_sub_dataset):
            # The first release stored even diagonal and final runs under TaskN.
            legacy = root / f"Task{checkpoint_id}"
            if not (output / "merge.jsonl").exists() and (legacy / "merge.jsonl").is_file():
                output = legacy
        if result:
            result = result.expanduser().resolve()
            output = result.parent
        if args.output_dir:
            output = args.output_dir.expanduser().resolve()
        predictions = result or output / "merge.jsonl"
        files.append(Path(task["eval_annotation_path"]))
        if generate:
            files.append(Path(task["test_data_path"]))
            print(f"Questions: {task['test_data_path']}")
        else:
            files.append(predictions)
        print(f"{task['name']}: {predictions} -> {output / 'Result.text'}", flush=True)
        jobs.append(dict(task, predictions=predictions, output=output))
    if args.dry_run:
        return 0

    missing = [p for p in files if not p.is_file()]
    if generate:
        missing.extend(Path(job["image_folder"]) for job in jobs if not Path(job["image_folder"]).is_dir())
        if not resolve_merged_model_path(str(checkpoint)):
            missing.append(checkpoint / "merged_model")
    if missing:
        raise FileNotFoundError("Missing evaluation inputs:\n" + "\n".join(map(str, missing)))
    if args.check:
        return 0

    _check_dependencies(generate, jobs)
    if generate:
        os.environ.setdefault("USE_TF", "0")
        for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
            os.environ[key] = str(args.cpu_threads)
        from .inference import predict
        predict(checkpoint, paths, jobs, gpus, args)
    for job in jobs:
        print(f"Scoring {job['name']}", flush=True)
        _score(job)
    return 0
