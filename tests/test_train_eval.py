"""Check the four examples without starting a GPU job."""
import shlex
import subprocess
from pathlib import Path

import pytest

import run
from config.benchmarks import BENCHMARKS


@pytest.mark.parametrize("backbone", ["llava", "qwen3vl"])
@pytest.mark.parametrize("benchmark", ["ucit", "trigap"])
def test_train_and_infer(backbone, benchmark, capsys, tmp_path):
    script = Path(run.__file__).parent / "scripts" / f"{backbone}_{benchmark}.sh"
    lines = script.read_text().splitlines()
    assert any("Average Final Performance" in line for line in lines)
    assert "[Optional] Average Immediate Performance" in lines[-4]
    assert all(line.startswith("# ") for line in lines[-3:])

    # Let Bash expand the loop, but only print the Python arguments.
    stub = tmp_path / "python"
    stub.write_text('#!/bin/sh\necho "python $*"\n')
    stub.chmod(0o755)

    def preview(source):
        output = subprocess.check_output(["/bin/bash"], input=source, text=True,
                                         cwd=tmp_path, env={"PATH": str(tmp_path)})
        return [shlex.split(line) for line in output.splitlines()]

    train, last = preview(script.read_text())
    enabled = "\n".join(lines[:-3] + [line.removeprefix("# ") for line in lines[-3:]])
    commands = preview(enabled)
    assert commands[:2] == [train, last]
    diagonal = commands[2:]
    tasks = list(map(str, range(len(BENCHMARKS[benchmark]))))
    options = ["--backbone", backbone, "--benchmark", benchmark, "--gpus", "0,1,2,3"]
    assert train == ["python", "run.py", "train", *tasks, *options]
    assert run.main([*train[2:], "--dry-run"]) == 0
    capsys.readouterr()

    assert len(diagonal) == len(tasks)
    for task, command in zip(tasks, diagonal):
        assert command == ["python", "run.py", "infer", task, *options]
        assert run.main([*command[2:], "--dry-run"]) == 0
        output = capsys.readouterr().out
        assert f"Task{task}_{backbone}/merged_model" in output
        name = BENCHMARKS[benchmark][int(task)]["name"]
        assert f"/{name}/diagonal/merge.jsonl" in output

    assert last == ["python", "run.py", "infer", *tasks, *options]
    assert run.main([*last[2:], "--dry-run"]) == 0
    output = capsys.readouterr().out
    assert f"Task{tasks[-1]}_{backbone}/merged_model" in output
    for task in BENCHMARKS[benchmark]:
        assert f"/{task['name']}/last/merge.jsonl" in output
