"""Regression checks for Prism scoring, checkpoint selection and ordered GPU output."""
import json

import pytest

import run
from backbone.shared.eval import launcher
from backbone.shared.eval.eval_ucit import ANLSEvaluator, CaptionEvaluator, DeepSeekR1Evaluator
from backbone.shared.eval.eval_unified import build_registry
from config.benchmarks import BENCHMARKS


def test_infer_zero_and_rescore_use_the_same_diagonal(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("PRISM_BACKBONE", raising=False)
    monkeypatch.setattr(launcher, "RESULTS_DIR", tmp_path)
    assert run.main(["infer", "0", "--dry-run"]) == 0
    log = capsys.readouterr().out
    assert "UCIT/oftnull/Task0_llava/merged_model" in log
    assert "gpus=0,1 batch_size=1 cpu_threads=4 temperature=0 conv_mode=vicuna_v1" in log
    assert "ImageNet-R/test_3000.json" in log
    result = tmp_path / "llava/ucit/oftnull/ImageNet-R/diagonal/merge.jsonl"
    assert str(result) in log
    assert run.main(["eval", "0", "--dry-run"]) == 0
    assert str(result) in capsys.readouterr().out
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("backbone,benchmark,template,task_id,stage", [
    ("llava", "ucit", "vicuna_v1", 0, "diagonal"),
    ("qwen3vl", "trigap", "qwen3vl", 9, "last"),
])
def test_experiment_command(backbone, benchmark, template, task_id, stage, tmp_path, capsys):
    checkpoint = tmp_path / f"Task{task_id}_{backbone}"
    assert run.main([
        "infer", "0", "--benchmark", benchmark, "--backbone", backbone, "--method", "oftnull",
        "--gpus", "0,3", "--checkpoint-task", str(task_id), "--model-path", str(checkpoint),
        "--stage", stage, "--batch-size", "1", "--temperature", "0", "--conv-mode", template,
        "--cpu-threads", "4", "--no-use-sub-dataset", "--dry-run",
    ]) == 0
    log = capsys.readouterr().out
    assert str(checkpoint / "merged_model") in log
    assert f"/{stage}/merge.jsonl" in log
    assert f"conv_mode={template}" in log
    assert BENCHMARKS[benchmark][0]["test_data_path"] in log


def test_checkpoint_selection_is_independent_of_output_stage(capsys):
    args = ["infer", "0", "--benchmark", "trigap", "--backbone", "qwen3vl", "--dry-run"]
    assert run.main([*args, "--checkpoint-task", "9"]) == 0
    log = capsys.readouterr().out
    assert "Task9_qwen3vl/merged_model" in log and "PMCVQA/last/merge.jsonl" in log
    assert run.main([*args, "--stage", "custom", "--method", "noft"]) == 0
    log = capsys.readouterr().out
    assert "Task0_qwen3vl/merged_model" in log and "PMCVQA/custom/merge.jsonl" in log
    assert "conv_mode=qwen3vl" in log


def test_subset_paths_keep_full_results_separate(capsys):
    for benchmark, filename in (("ucit", "test_3000_sub.json"), ("trigap", "test_sub10pct.json")):
        assert run.main(["infer", "0", "--benchmark", benchmark, "--use-sub-dataset", "--dry-run"]) == 0
        log = capsys.readouterr().out
        assert filename in log and "diagonal_sub/merge.jsonl" in log


def test_temperature_controls_generation():
    from backbone.shared.eval.inference import _generation_options

    assert _generation_options(0) == dict(do_sample=False, num_beams=1, max_new_tokens=128, use_cache=True)
    assert _generation_options(0.5)["do_sample"] is True
    assert _generation_options(0.5)["temperature"] == 0.5


@pytest.mark.parametrize("benchmark", ["ucit", "trigap"])
def test_original_eval_tasks(benchmark, tmp_path, monkeypatch, capsys):
    registry = build_registry()
    tasks = BENCHMARKS[benchmark]
    monkeypatch.setattr(launcher, "RESULTS_DIR", tmp_path)
    for task in tasks:
        name = task["name"]
        scorer = registry._evaluators[name.lower().replace("-", "")]
        if name in ("Vizcap", "Flickr30k"):
            assert isinstance(scorer, CaptionEvaluator)
            assert task["eval_annotation_path"].endswith("/val_coco_type_3000.json")
        else:
            expected = ANLSEvaluator if name in ("DocVQA", "InfographicVQA") else DeepSeekR1Evaluator
            assert isinstance(scorer, expected)
            assert task["test_data_path"] == task["eval_annotation_path"]
        assert task["test_data_path"].endswith("/test_3000.json" if benchmark == "ucit" else "/test.json")
    assert run.main(["infer", "0", "2", "--benchmark", benchmark, "--backbone", "qwen3vl",
                     "--gpus", "0,3", "--dry-run"]) == 0
    log = capsys.readouterr().out
    assert "Task2_qwen3vl/merged_model" in log
    assert "Task2/merge.jsonl" in log
    assert tasks[0]["test_data_path"] in log and tasks[2]["test_data_path"] in log
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("args", [
    ["infer", "6", "--benchmark", "ucit"],
    ["infer", "0", "--benchmark", "trigap", "--checkpoint-task", "10"],
    ["infer", "0", "--gpus", "0,0"],
    ["infer", "0", "--batch-size", "0"],
    ["infer", "0", "--cpu-threads", "0"],
    ["infer", "0", "--temperature", "nan"],
    ["infer", "0", "--stage", "../other"],
    ["infer", "0", "--backbone", "qwen3vl", "--conv-mode", "vicuna_v1"],
    ["eval", "0", "1", "--result-file", "answers.jsonl"],
    ["eval", "0", "1", "--output-dir", "same"],
])
def test_invalid_eval_selection(args):
    with pytest.raises(SystemExit):
        run.main([*args, "--dry-run"])


def test_custom_checkpoint_needs_no_training_history(tmp_path, monkeypatch, capsys):
    task = BENCHMARKS["trigap"][0]
    split = tmp_path / "test.json"
    split.write_text("[]")
    monkeypatch.setitem(task, "test_data_path", str(split))
    monkeypatch.setitem(task, "eval_annotation_path", str(split))
    monkeypatch.setitem(task, "image_folder", str(tmp_path))
    monkeypatch.setattr(launcher, "RESULTS_DIR", tmp_path / "results")
    merged = tmp_path / "Task9_qwen3vl" / "merged_model"
    merged.mkdir(parents=True)
    (merged / "config.json").write_text("{}")
    (merged / "model.safetensors").touch()
    assert run.main(["infer", "0", "--backbone", "qwen3vl", "--benchmark", "trigap",
                     "--model-path", str(merged), "--check"]) == 0
    assert "PMCVQA/Task9_qwen3vl/merge.jsonl" in capsys.readouterr().out
    assert not (tmp_path / "results").exists()


def test_caption_dependencies_checked_before_generation(monkeypatch):
    monkeypatch.setattr(launcher, "find_spec", lambda name: None if name == "pycocoevalcap" else True)
    with pytest.raises(ValueError, match="requirements/eval.txt"):
        launcher._check_dependencies(True, [{"name": "Flickr30k"}])
    launcher._check_dependencies(True, [{"name": "ChemVQA"}])


def test_chemvqa_keeps_original_id_lookup(tmp_path, monkeypatch):
    # Both results use the last annotation for an identical question_id.
    annotation = tmp_path / "questions.json"
    annotation.write_text(json.dumps([
        {"question_id": "mol", "text": "first", "answer": "A"},
        {"question_id": "mol", "text": "second", "answer": "B"},
    ]))
    predictions = tmp_path / "answers.jsonl"
    predictions.write_text(
        '{"question_id":"mol","prompt":"first","text":"a"}\n'
        '{"question_id":"mol","prompt":"second","text":"b"}\n'
    )
    monkeypatch.setitem(BENCHMARKS["trigap"][7], "eval_annotation_path", str(annotation))
    out = tmp_path / "score"
    assert run.main(["eval", "7", "--benchmark", "trigap", "--result-file", str(predictions),
                     "--output-dir", str(out)]) == 0
    assert (out / "Result.text").read_text() == "Samples: 2\nAccuracy: 50.00%\n"
    assert [p["ground_truth"] for p in json.loads((out / "ans_gt.json").read_text())] == ["B", "B"]


@pytest.mark.parametrize("stage", ["last", "Task9"])
def test_rescore_anls_from_inference_output(tmp_path, monkeypatch, stage):
    monkeypatch.setattr(launcher, "RESULTS_DIR", tmp_path)
    annotation = tmp_path / "annotations.json"
    annotation.write_text('[{"question_id": 1, "answer": ["cat", "hat"]}]')
    monkeypatch.setitem(BENCHMARKS["trigap"][1], "eval_annotation_path", str(annotation))
    folder = tmp_path / "qwen3vl/trigap/oftnull/DocVQA" / stage
    folder.mkdir(parents=True)
    (folder / "merge.jsonl").write_text('{"question_id":"1","text":"CAP"}\n')
    args = ["eval", "1", "--backbone", "qwen3vl", "--benchmark", "trigap", "--checkpoint-task", "9"]
    assert run.main([*args, "--check"]) == 0
    assert not (folder / "Result.text").exists()
    assert run.main(args) == 0
    assert (folder / "Result.text").read_text() == "Samples: 1\nANLS: 66.67%\n"


@pytest.mark.parametrize("size", [1, 2, 4, 8])
def test_caption_order_across_gpu_shards(tmp_path, size):
    from backbone.shared.eval.inference import _merge, _shard

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    rows = [f"caption {i}\n" for i in range(5)]
    for rank in reversed(range(size)):
        (scratch / f"{rank}.jsonl").write_text("".join(_shard(rows, rank, size)))
    result = tmp_path / "merge.jsonl"
    _merge({"scratch": scratch, "predictions": result}, size)
    assert result.read_text() == "".join(rows)
