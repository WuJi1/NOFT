# Evaluation

Use the backbone’s [environment](installation.md#evaluation-dependencies) and
[test files](data.md). Run commands from the repository root. The task IDs
after `infer` select test sets. `--checkpoint-task` selects the training
checkpoint and defaults to the largest requested task ID.

## Evaluation metrics

The [four shell scripts](../scripts/) train and evaluate the final checkpoint
on GPUs `0,1,2,3` by default. To evaluate Average Immediate Performance,
uncomment the three lines from `for` through `done` at the end of the script.

| Metric | Commands | Scores to average |
| --- | --- | --- |
| Average Final Performance | Pass all task IDs to one `infer` command. All tasks use the final checkpoint. | `last/Result.text` |
| Average Immediate Performance | Run `infer` once per task with a single ID. Each task uses its own checkpoint. | `diagonal/Result.text` |

For each metric, average the six UCIT or ten TriGap task scores with equal
weight. With the optional loop enabled, the script evaluates the final task
twice and saves the results in separate directories.

## Evaluate a checkpoint

With the [NOFT defaults](../config/run_config.py), the following command
loads `checkpoints/UCIT/oftnull/Task0_llava/merged_model/`, evaluates the
full ImageNet-R test split and writes the scores to
`results/llava/ucit/oftnull/ImageNet-R/diagonal/Result.text`.

```bash
python run.py infer 0
```

This command evaluates the final Qwen3-VL checkpoint on PMCVQA and ChemVQA.

```bash
python run.py infer 0 7 --checkpoint-task 9 --backbone qwen3vl --benchmark trigap --stage last
```

The launcher loads the selected checkpoint once on each of GPUs `0,1`.
Use `--gpus 0` for a single GPU. The experiments use BF16, `--batch-size 1`
per GPU, `--cpu-threads 4` per worker and greedy generation
(`--temperature 0`) with at most 128 new tokens. The default prompt
template is `vicuna_v1` for LLaVA and `qwen3vl` for Qwen3-VL. Multi-GPU
inference restores the original question order before scoring.

## Result directories

`--checkpoint-task` selects weights. `--stage` names the output directory.
When you omit `--stage`, the launcher chooses the directory as follows.

| Example | Checkpoint | Stage |
| --- | --- | --- |
| `infer 0` | Task 0 | `diagonal` |
| `infer 0 --checkpoint-task 5` on UCIT | Task 5 | `last` |
| `infer 0 1 2` | Task 2 | `Task2` |

Evaluating a single task on its own checkpoint uses `diagonal`. Other
evaluations use `last` for the final checkpoint or `TaskN` for intermediate
checkpoints. To save one result under a different name, pass `--stage NAME`.

- `--dry-run` prints paths. `--check` verifies the input paths without loading the model.
- `NOFT_CHECKPOINT_DIR` defaults to `checkpoints/`. Use `--model-path` for a custom task directory or its `merged_model/` folder. When you omit `--checkpoint-task` with a custom path, the output folder uses the task directory name.
- `NOFT_RESULT_DIR` defaults to `results/` and takes precedence over the earlier `NOFT_RESULTS_DIR` alias. Both `--method noft` and `--method oftnull` use `<backbone>/<benchmark>/oftnull/<dataset>/<stage>/`. For one dataset, `--output-dir` selects an exact destination.
- The default `--no-use-sub-dataset` evaluates the full split. `--use-sub-dataset` reads precomputed `*_sub.json` files for UCIT or `*_sub10pct.json` files for TriGap and adds `_sub` to automatic stage names.

Each task produces `merge.jsonl` (predictions), `ans_gt.json` (prediction
and reference pairs) and `Result.text` (scores). Running inference again
with the same destination replaces those outputs.

## Score saved predictions

Use `eval` with the same tasks, benchmark, backbone, checkpoint ID and stage
to recompute scores on CPU without loading model weights. Without an explicit
stage, `eval` also checks the older `TaskN/` layout if the new directory
has no predictions.

```bash
python run.py eval 0
python run.py eval 0 7 --checkpoint-task 9 --backbone qwen3vl --benchmark trigap --stage last
```

You can also supply one existing JSONL file. Each line must contain
`question_id` and `text`. Use `--output-dir` to keep the new scores separate
from existing results. Otherwise the scores go next to the input file.

```bash
python run.py eval 7 --benchmark trigap \
    --result-file results/qwen3vl/trigap/oftnull/ChemVQA/last/merge.jsonl \
    --output-dir results/rescored/ChemVQA
```

## Original scoring rules

| Test sets | Metric |
| --- | --- |
| DocVQA, InfographicVQA | [ANLS](../backbone/shared/eval/eval_ucit.py) against the best matching reference |
| Vizcap, Flickr30k | [Mean](../backbone/shared/eval/eval_caption.py) of BLEU-1 through BLEU-4, METEOR, ROUGE-L and CIDEr, scaled by 100 |
| All other UCIT and TriGap tasks | [Case-insensitive exact match](../backbone/shared/eval/eval_deepseek_r1.py) |

The original exact-match script indexes annotations by `question_id`.
For repeated IDs in ChemVQA, the last annotation for that ID supplies the
reference for every matching prediction. The caption script assigns image
IDs by row position, so keep the prediction file in test-set order.
