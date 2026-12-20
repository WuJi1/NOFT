# Installation

Run the commands from the repository root on Linux with a case-sensitive
filesystem. Training uses an NVIDIA GPU with BF16 support by default.

## Environment setup

We tested both backbones with **Python 3.10.20**, [PyTorch 2.8.0 and
Torchvision 0.23.0 for CUDA 12.8](../requirements/torch.txt), and
[DeepSpeed 0.18.3](../requirements/common.txt). Create a Python 3.10 environment
and install the PyTorch wheels before installing the backbone dependencies.

Choose `profile=llava` or `profile=qwen3vl` on the first line. Run the block
once for each backbone you need. Keep the two environments separate so that
installing Qwen3-VL preserves your LLaVA or Prism setup.

```bash
profile=llava
conda create -y -n "noft-${profile}" python=3.10 pip
conda activate "noft-${profile}"
python -m pip install -r requirements/torch.txt
python -m pip install -r "requirements/${profile}.txt"
python -m pip install -e '.[test]'
```

The editable install adds the local packages and pytest. Both backbones
can train without the optional `flash-attn` package.

## Dependencies shared with Prism

The [shared requirements](../requirements/common.txt) and
[LLaVA requirements](../requirements/llava.txt) follow Prism’s
[base](https://github.com/LAMDA-CL/Prism/blob/main/requirements/base.txt) and
[training](https://github.com/LAMDA-CL/Prism/blob/main/requirements/train.txt)
versions. We also pin Protobuf for LLaVA checkpoints that ship only
`tokenizer.model`. It works with SentencePiece to build the fast tokenizer.

- NOFT includes its own [PEFT implementation](../PEFT/). You can skip the PyPI `peft` package.
- BF16 image training needs neither `torchaudio` nor `bitsandbytes`. The [launcher](../run.py) disables experiment tracking with `--report_to none`.
- The training code does not use SciPy, scikit-learn, timm, einops-exts, TensorFlow or the demo UI.

## What changes for Qwen3-VL

[Qwen3-VL](../requirements/qwen3vl.txt) loads the model and processor directly
from Transformers. The table shows the versions we used for training.

| Package | LLaVA | Qwen3-VL | Why it changes |
| --- | --- | --- | --- |
| `transformers` | 4.31.0 | 4.57.0 | [4.57 adds Qwen3-VL](https://github.com/huggingface/transformers/releases/tag/v4.57.0#qwen3-vl), including `Qwen3VLForConditionalGeneration`. |
| `tokenizers` | 0.13.3 | 0.22.2 | Transformers 4.57.0 requires `>=0.22.0,<=0.23.0`. |
| `accelerate` | 0.21.0 | 1.7.0 | The PyTorch Trainer in 4.57.0 requires `>=0.26.0`. |

The [Transformers dependency table](https://github.com/huggingface/transformers/blob/v4.57.0/src/transformers/dependency_versions_table.py)
lists the supported ranges. The [launcher](../run.py) selects
`--evaluation_strategy` for LLaVA and `--eval_strategy` for Qwen3-VL. The
[training entry point](../backbone/shared/train/train.py) passes `tokenizer`
to the LLaVA Trainer and `processing_class` to the Qwen3-VL Trainer.
Selecting `--backbone qwen3vl` handles both changes. The image training
pipeline uses `AutoProcessor` directly and does not require `qwen-vl-utils`.

### If Transformers 4.57.0 is unavailable

[PyPI withdrew 4.57.0](https://pypi.org/project/transformers/4.57.0/) because
of a packaging issue. We retain the exact pin for reproducibility. If your
index omits that version, replace the requirements installation line above
with the following command in the Qwen3-VL environment, then run the editable
install. We checked [4.57.1](https://github.com/huggingface/transformers/releases/tag/v4.57.1)
with a small CPU training test. Our full training setup uses 4.57.0.

```bash
python -m pip install -r requirements/common.txt \
    transformers==4.57.1 tokenizers==0.22.2 accelerate==1.7.0
```

## Optional FlashAttention for LLaVA

The [LLaVA entry point](../backbone/shared/train/train_mem.py) tries to load
FlashAttention. We pin [2.8.3](../requirements/flash-attn.txt) to match
[Prism](https://github.com/LAMDA-CL/Prism/blob/main/requirements/flash-attn.txt).
If the import fails, LLaVA logs a warning and uses default attention, which
can increase GPU memory usage. Our LLaVA run on UCIT used default attention.
Skip this step to match that run. [Qwen3-VL](../backbone/qwen3vl/train_mem.py) uses Transformers’
attention backend and needs no separate FlashAttention installation.

For FlashAttention, use a wheel compatible with your Python, PyTorch, CUDA,
PyTorch C++ ABI and system glibc. For a [source build](https://github.com/Dao-AILab/flash-attention/tree/v2.8.3#installation-and-features),
install a matching CUDA toolkit and C++ compiler. Run these commands in the
LLaVA environment after the steps above. The last command checks that the
training code can load the extension.

```bash
python -m pip install setuptools wheel packaging psutil
python -m pip install --no-build-isolation -r requirements/flash-attn.txt
python -c "from backbone.shared.train import llama_flash_attn_monkey_patch; import flash_attn; print(flash_attn.__version__)"
```

If the check reports a missing `GLIBC` version, use a wheel built for your
system or skip FlashAttention. `pip check` alone cannot detect this issue.

## Evaluation dependencies

Install [the evaluation packages](../requirements/eval.txt) in each environment
you use for inference. They include `shortuuid` for prediction IDs and
[Prism’s COCO dependencies](https://github.com/LAMDA-CL/Prism/blob/main/requirements/eval.txt)
for Vizcap and Flickr30k.

```bash
python -m pip install -r requirements/eval.txt
```

For the two caption tasks we used Java 8. The COCO evaluator runs SPICE
even though the original seven-metric average excludes it. To prepare its
Stanford CoreNLP files before evaluating, run the following commands once
in an environment with network access.

```bash
conda install -y -c conda-forge openjdk=8
java -version
python -m pycocoevalcap.spice.get_stanford_models
```

For offline evaluation, make sure `stanford-corenlp-3.6.0.jar` and
`stanford-corenlp-3.6.0-models.jar` are present in the installed
`pycocoevalcap/spice/lib/` directory. See the [evaluation guide](evaluation.md).

## Check the environment

```bash
python -m pip check
export USE_TF=0
python - <<'PY'
from pathlib import Path
import sys
import PEFT, accelerate, deepspeed, tokenizers, torch, torchvision, transformers
from PEFT import OFTNullConfig

assert Path(PEFT.__file__).resolve() == Path("PEFT/__init__.py").resolve()
print("Python", sys.version.split()[0], "DeepSpeed", deepspeed.__version__)
print("PyTorch", torch.__version__, "Torchvision", torchvision.__version__, "CUDA", torch.version.cuda)
print("Visible GPUs", torch.cuda.device_count())
print("Transformers", transformers.__version__)
print("Tokenizers", tokenizers.__version__, "Accelerate", accelerate.__version__)
if transformers.__version__ == "4.31.0":
    import google.protobuf, sentencepiece
    from backbone.shared.train.trainer import MLLMTrainer
else:
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from backbone.qwen3vl.trainer import Qwen3VLTrainer
PY
python -m pytest -q
```

See [Models and data](data.md) to configure and check the training inputs.
