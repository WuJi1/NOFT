# Models and training data

Download the weights for your backbone, its required components and the training split of your chosen benchmark under their respective terms. The paths below are relative to the repository root.

## Model paths

| Environment variable | Default path | Source |
| --- | --- | --- |
| `NOFT_LLAVA_PATH` | `models/llava-v1.5-7b` | [LLaVA-v1.5-7B](https://huggingface.co/liuhaotian/llava-v1.5-7b) |
| `NOFT_PROJECTOR_PATH` | `$NOFT_LLAVA_PATH/mm_projector.bin` | [LLaVA multimodal projector for Task 0](https://huggingface.co/liuhaotian/llava-v1.5-7b/blob/main/mm_projector.bin) |
| `NOFT_QWEN_PATH` | `models/Qwen3-VL-8B-Instruct` | [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) |
| `NOFT_CLIP_PATH` | `models/clip-vit-large-patch14-336` | [CLIP ViT-L/14 336px](https://huggingface.co/openai/clip-vit-large-patch14-336) |

LLaVA Task 0 reads projector parameters with `mm_projector.` in their keys. If the projector is stored separately, set `NOFT_PROJECTOR_PATH` to the matching file. Only load weights from sources you trust. Qwen3-VL uses its native visual encoder and merger. Both training paths configure auxiliary CLIP towers.

To use existing files, set the relevant variables before running Python.

```bash
export NOFT_UCIT_ROOT=/path/to/UCIT
export NOFT_TRIGAP_ROOT=/path/to/TriGap
export NOFT_CLIP_PATH=/path/to/clip-vit-large-patch14-336
export NOFT_LLAVA_PATH=/path/to/llava-v1.5-7b
export NOFT_QWEN_PATH=/path/to/Qwen3-VL-8B-Instruct
```

## UCIT

Download the [UCIT instructions](https://huggingface.co/datasets/HaiyangGuo/UCIT) and the [images for each task](https://github.com/Ghy0501/HiDe-LLaVA#ucit-benchmark). Put the task directories and images under `datasets/UCIT` or `$NOFT_UCIT_ROOT`.

| Task | Directory | Training file |
| --- | --- | --- |
| 0 | ImageNet-R | train.json |
| 1 | ArxivQA | train_4w.json |
| 2 (Vizcap) | VizWiz | train.json |
| 3 | IconQA | train.json |
| 4 | CLEVR | train_4w.json |
| 5 | Flickr30k | train_brief_4w.json |

Image references are relative to the UCIT root. Use the training splits specified in [UCIT.py](../config/benchmarks/UCIT.py), including the sampled files listed above.

For evaluation, each directory also needs `test_3000.json`. Place the corresponding `val_coco_type_3000.json` annotations in both `VizWiz/` and `Flickr30k/`. Keep the test records in their original order for caption scoring.

## TriGap

Use the [TriGap dataset](https://huggingface.co/datasets/JuntaoTang/TriGap). Under `datasets/TriGap` or `$NOFT_TRIGAP_ROOT`, place the task files at `instructions/<task>/train.json`. Image paths are relative to `images/`.

The [task order](../config/benchmarks/TriGap.py) is PMCVQA, DocVQA, ChartQA, IconQA, InfographicVQA, ArxivQA, Roadside, ChemVQA, FloodNetVQA and CLEVR.

For evaluation, place each `test.json` beside its `train.json`. The [evaluation scripts](evaluation.md) read the questions and reference answers from this file.

## Training examples

Each training JSON file contains an array of Prism conversation records. Preserve the order of turns and the `<image>` placeholders. A single-image record has this form.

```json
[
  {
    "image": "example.jpg",
    "conversations": [
      {"from": "human", "value": "<image>\nWhat color is the car?"},
      {"from": "gpt", "value": "Blue."}
    ]
  }
]
```

## Check training inputs

Preview the commands for the first two tasks, then check the local paths. Neither command starts training. The path check does not load the model or read every image.

```bash
python run.py train 0 1 --backbone llava --benchmark ucit --dry-run
python run.py train 0 1 --backbone llava --benchmark ucit --check
```
