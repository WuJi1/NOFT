"""Check the training launcher without starting DeepSpeed or loading checkpoints."""
import shlex
from pathlib import Path
from types import SimpleNamespace

import pytest

import run
from config.benchmarks import BENCHMARKS


batch_cases = pytest.mark.parametrize(
    "backbone,benchmark,first_batch,later_batch",
    [
        ("llava", "ucit", 8, 6),
        ("llava", "trigap", 12, 8),
        ("qwen3vl", "ucit", 6, 6),
        ("qwen3vl", "trigap", 8, 8),
    ],
)


def value(command, key):
    assert command.count(key) == 1
    return command[command.index(key) + 1]


@batch_cases
def test_training_sequence(tmp_path, monkeypatch, capsys, backbone, benchmark, first_batch, later_batch):
    monkeypatch.setattr(run, "OUTPUT_ROOT", tmp_path / "logs")
    monkeypatch.setattr(run.subprocess, "run", lambda *a, **kw: pytest.fail("Started training"))
    tasks = BENCHMARKS[benchmark]
    ids = list(map(str, range(len(tasks))))
    assert run.main(["train", *ids, "--backbone", backbone, "--benchmark", benchmark,
                     "--seed", "7", "--dry-run"]) == 0
    commands = [shlex.split(line) for line in capsys.readouterr().out.splitlines()]
    assert len(commands) == len(tasks)
    assert not list(tmp_path.iterdir())
    for i, cmd in enumerate(commands):
        assert value(cmd, "--method") == "oftnull"
        assert value(cmd, "--seed") == "7"
        assert value(cmd, "--data_path") == tasks[i]["train_data_path"]
        assert value(cmd, "--task_num") == str(len(tasks))
        assert "--include=localhost:0,1,2,3" in cmd
        assert value(cmd, "--per_device_train_batch_size") == str(first_batch if i == 0 else later_batch)
        assert value(cmd, "--gradient_accumulation_steps") == "1"
        assert value(cmd, "--learning_rate") == ("1e-4" if backbone == "qwen3vl" else "2e-4")
        assert value(cmd, "--num_train_epochs") == "1"
        assert value(cmd, "--lr_scheduler_type") == "cosine"
        assert value(cmd, "--bf16") == "True"
        assert value(cmd, "--save_strategy") == "no"
        assert Path(value(cmd, "--output_dir")).name == f"Task{i}_{backbone}"
        if i:
            assert value(cmd, "--previous_task_model_path") == value(commands[i - 1], "--output_dir")
        else:
            assert "--previous_task_model_path" not in cmd
        assert ("--pretrain_mm_mlp_adapter" in cmd) == (i == 0 and backbone == "llava")


@batch_cases
def test_model_defaults_for_every_task(backbone, benchmark, first_batch, later_batch):
    from core.config_loader import ModelArguments, merge_method_config_into

    blocks = 32 if backbone == "llava" else 64
    for i in range(len(BENCHMARKS[benchmark])):
        cfg = ModelArguments(backbone=backbone, benchmark=benchmark, cur_task=i)
        merge_method_config_into(cfg)
        assert (cfg.oft_r, cfg.null_thres) == (blocks, 0.2)
        assert (cfg.oftnull_gradient_probe_fraction, cfg.oftnull_gradient_probe_batches) == (0.05, -1)
        assert cfg.oftnull_gradient_probe_micro_batch_size == later_batch
        assert cfg.post_train_covariance_batch_size_by_task[benchmark][i] == 2 * (first_batch if i == 0 else later_batch)
        assert (cfg.oftnull_gradient_grouping_restarts, cfg.oftnull_gradient_grouping_candidate_topk,
                cfg.oftnull_gradient_grouping_max_swaps) == (4, 2, 50)


@batch_cases
@pytest.mark.parametrize("gpus", ["0", "0,3", "0,1,2,3"])
def test_reference_batch_with_fewer_gpus(backbone, benchmark, first_batch, later_batch, gpus, capsys):
    assert run.main(["train", "0", "1", "--backbone", backbone, "--benchmark", benchmark,
                     "--gpus", gpus, "--dry-run"]) == 0
    commands = capsys.readouterr().out.splitlines()
    for line, expected in zip(commands, [first_batch, later_batch], strict=True):
        cmd = shlex.split(line)
        batch = int(value(cmd, "--per_device_train_batch_size"))
        steps = int(value(cmd, "--gradient_accumulation_steps"))
        assert batch * len(gpus.split(",")) * steps == expected * 4
        assert value(cmd, "--seed") == "42"


def test_custom_batch_and_accumulation(capsys):
    args = ["train", "0", "--benchmark", "trigap", "--gpus", "0,3", "--batch-size", "4", "--dry-run"]
    assert run.main(args) == 0
    assert value(shlex.split(capsys.readouterr().out), "--gradient_accumulation_steps") == "6"
    assert run.main([*args, "--accumulation", "3"]) == 0
    cmd = shlex.split(capsys.readouterr().out)
    assert value(cmd, "--per_device_train_batch_size") == "4"
    assert value(cmd, "--gradient_accumulation_steps") == "3"
    with pytest.raises(SystemExit):
        run.main([*args, "--accumulation", "0"])


def test_continual_history_is_required(tmp_path):
    previous = tmp_path / "Task1_llava"
    anchor = tmp_path / "Task0_llava"
    anchor.mkdir()
    with pytest.raises(FileNotFoundError, match="visual_covariance"):
        run._check_noft_history(str(previous), "_llava")
    for modality in ("visual", "text"):
        for kind in ("covariance", "num_samples"):
            (anchor / f"{modality}_{kind}.safetensors").write_bytes(b"fixture")
    run._check_noft_history(str(previous), "_llava")


def test_checkpoint_has_to_exist_when_starting_later(tmp_path):
    task = {"previous_task": str(tmp_path / "Task1_qwen3vl")}
    with pytest.raises(FileNotFoundError, match="merged_model"):
        run._check_previous_task(task, "qwen3vl")


def test_out_of_order_tasks_are_rejected():
    with pytest.raises(SystemExit):
        run.main(["train", "0", "2", "--dry-run"])


def test_retry_dispatch(tmp_path, monkeypatch):
    calls = []

    def launch(command, **kwargs):
        calls.append(command)
        if len(calls) == 1:
            kwargs["stdout"].write("CUDA out of memory\n")
            return SimpleNamespace(returncode=1)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(run, "OUTPUT_ROOT", tmp_path)
    monkeypatch.setattr(run, "_check_inputs", lambda *_: None)
    monkeypatch.setattr(run.subprocess, "run", launch)
    assert run.main(["train", "0", "--batch-size", "8", "--gpus", "0,1"]) == 0
    assert [value(c, "--per_device_train_batch_size") for c in calls] == ["8", "4"]
    assert [value(c, "--gradient_accumulation_steps") for c in calls] == ["2", "4"]
