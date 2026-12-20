# NOFT

Official PyTorch implementation of [**Null-Space Orthogonal Fine-Tuning for Multimodal Continual Instruction Tuning**](https://openreview.net/forum?id=5VKK6p9F7b) (ICLR 2027).

We propose **Null-space Orthogonal Fine-Tuning (NOFT)**, which parameterizes task-specific transformations to jointly satisfy the null-space and orthogonality constraints, thereby improving stability during continual adaptation. To enhance plasticity under OFT’s fixed block-diagonal structure, NOFT further introduces **plasticity-aware permutation**, which rearranges the positions of trainable blocks to capture more gradient information from the current task without increasing the parameter budget.

<a href="README_imgs/iclr_overview.pdf"><img src="README_imgs/overview.png" width="100%" alt="NOFT adapts the language model’s feed-forward layers through a null-space-constrained transformation (a) and a plasticity-aware permutation (b)."></a>

## TODO

- [x] Release the basic training and evaluation code for NOFT.
- [ ] Release accelerated code for gradient collection.
- [ ] Release accelerated code for covariance computation.

## Requirements

Both backbones use **Python 3.10** and PyTorch 2.8.0 with CUDA 12.8, following [Prism’s training setup](https://github.com/LAMDA-CL/Prism/tree/main/requirements). See the [installation guide](docs/installation.md) for setup commands.

| Model weights | Requirements |
| --- | --- |
| [LLaVA-v1.5-7B](https://huggingface.co/liuhaotian/llava-v1.5-7b), including [mm_projector.bin](https://huggingface.co/liuhaotian/llava-v1.5-7b/blob/main/mm_projector.bin) | [requirements/llava.txt](requirements/llava.txt) · [FlashAttention 2.8.3](docs/installation.md#optional-flashattention-for-llava) (optional) |
| [Qwen3-VL-8B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | [requirements/qwen3vl.txt](requirements/qwen3vl.txt) |

> **Please note** that Qwen3-VL uses newer versions of `transformers`, `tokenizers`, and `accelerate` than LLaVA. We recommend separate environments.

## Quick Start

1. Download your backbone and [CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14-336) to `models/`.
2. Download the [UCIT instructions](https://huggingface.co/datasets/HaiyangGuo/UCIT) and [images](https://github.com/Ghy0501/HiDe-LLaVA#ucit-benchmark) or follow the [TriGap download guide](https://huggingface.co/datasets/JuntaoTang/TriGap). Place the files under `datasets/` as shown in the [data guide](docs/data.md).
3. Activate the environment for your backbone and install the [evaluation dependencies](docs/installation.md#evaluation-dependencies).

For example, run these commands from the repository root to train LLaVA on **UCIT Task 0 (ImageNet-R)** and evaluate the saved checkpoint.

```bash
python run.py train 0 --backbone llava --benchmark ucit --gpus 0,1,2,3
python run.py infer 0 --backbone llava --benchmark ucit --gpus 0,1,2,3
```

The optional training argument `--seed` defaults to `42`.

> Our [defaults](config/methods/oftnull.py) assume **4 GPUs with 48 GB each** and automatically adjust gradient accumulation on 1 or 2 GPUs to keep the global batch size at 24 for UCIT and 32 for TriGap. Use `--batch-size` and `--accumulation` to override the per-GPU batch size and accumulation steps.

### Shell scripts

For a full experiment, run one of the [shell scripts](scripts/) below. Each script trains on all tasks and evaluates the final checkpoint on every test set. The mean of these scores is [Average Final Performance](docs/evaluation.md#evaluation-metrics).

```bash
bash scripts/llava_ucit.sh
bash scripts/llava_trigap.sh
bash scripts/qwen3vl_ucit.sh
bash scripts/qwen3vl_trigap.sh
```

For [Average Immediate Performance](docs/evaluation.md#evaluation-metrics), uncomment the optional loop at the end of the script to evaluate each task with its own checkpoint.

## Acknowledgements

We thank the authors of [Prism](https://github.com/LAMDA-CL/Prism) and [BOFT](https://github.com/wy1iu/butterfly-oft) for sharing their code.

## Contact

If you encounter any issues or have questions about using the code, feel free to contact me [wuji98@stu.xjtu.edu.cn](mailto:wuji98@stu.xjtu.edu.cn).
