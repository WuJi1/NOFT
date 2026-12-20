# Third-party notices

The NOFT training and evaluation code adapts [Prism](https://github.com/LAMDA-CL/Prism) by LAMDA-CL. Its original 2026 copyright and MIT permission notice are included in [LICENSE](LICENSE). This distribution adds the NOFT adapter, gradient calibration, covariance updates, merged checkpoints and Qwen3-VL support.

- The local [PEFT](PEFT/) package derives from [Hugging Face PEFT](https://github.com/huggingface/peft) via Prism. It retains the training wrapper and module selection utilities used by the NOFT tuner.
- The [LLaVA backbone](backbone/llava/) and parts of the shared training pipeline derive from [LLaVA](https://github.com/haotian-liu/LLaVA). The training entry point also credits [FastChat](https://github.com/lm-sys/FastChat) and [Stanford Alpaca](https://github.com/tatsu-lab/stanford_alpaca).
- The [evaluation package](backbone/shared/eval/) retains the UCIT and TriGap scoring functions from Prism. The launcher and model loading code support NOFT merged checkpoints. Unused tasks and external judge utilities are omitted.

Retained source headers identify upstream authors and terms. See the included [Apache License 2.0](licenses/Apache-2.0.txt) for Apache-licensed components.

The project uses [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL), [UCIT](https://github.com/Ghy0501/HiDe-LLaVA) and [TriGap](https://huggingface.co/datasets/JuntaoTang/TriGap). Model weights and datasets are separate downloads. Their respective licenses and usage conditions apply.
