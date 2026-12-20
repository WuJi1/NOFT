"""Image question answering from one merged NOFT task checkpoint per GPU."""
from __future__ import annotations

import json
import shutil
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoConfig, AutoProcessor, AutoTokenizer

from backbone.shared.data.image_finder import ImageFinder
from backbone.shared.model_loading import quiet_hf_checkpoint_load_messages
from backbone.shared.multimodal.conversation import conv_templates
from backbone.shared.multimodal.data_processor import process_images, tokenizer_image_token
from config.backbone.constants import DEFAULT_IMAGE_TOKEN, DEFAULT_IM_END_TOKEN, DEFAULT_IM_START_TOKEN
from config.backbone.qwen3vl import processor_resolution_kwargs
from config.backbone.registry import import_mllm_model_class


def load_checkpoint(checkpoint, backbone, paths, device):
    """Restore the merged network directly. NOFT adapters and covariance files are training-only."""
    merged = checkpoint / "merged_model"
    model_class = import_mllm_model_class(backbone)
    config = AutoConfig.from_pretrained(merged)
    expected_type = "qwen3_vl" if backbone == "qwen3vl" else "llava"
    if config.model_type != expected_type:
        raise ValueError(f"Expected a {backbone} checkpoint, found {config.model_type} at {merged}")
    # These auxiliary encoders are never used by the merged model during generation.
    # Their saved paths can point to the original training machine.
    for key in ("mm_text_tower", "routing_vision_tower"):
        if hasattr(config, key):
            delattr(config, key)
    if backbone == "llava":
        config.mm_vision_tower = paths["CLIP_PATH"]
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    with quiet_hf_checkpoint_load_messages(context=str(merged)):
        model = model_class.from_pretrained(
            merged, config=config, low_cpu_mem_usage=True, torch_dtype=dtype,
        )
    if backbone == "qwen3vl":
        # Older checkpoints saved the processor only at the task root.
        source = next((p for p in (checkpoint, merged) if (p / "preprocessor_config.json").is_file()),
                      paths["BASE_MODEL_PATH"])
        processor = AutoProcessor.from_pretrained(source, **processor_resolution_kwargs())
        tokenizer = processor.tokenizer
        model.set_processor(processor)
    else:
        tokenizer = AutoTokenizer.from_pretrained(merged, use_fast=False)
        tower = model.get_vision_tower()
        if not tower.is_loaded:
            tower.load_model()
        tower.to(dtype=dtype)
        processor = tower.image_processor
    model.set_tokenizer(tokenizer)
    model.to(device).eval()
    return model, tokenizer, processor


def _read_image(finder, name):
    with Image.open(finder.find(name)) as image:
        return image.convert("RGB")


def _generation_options(temperature):
    options = dict(do_sample=temperature > 0, num_beams=1, max_new_tokens=128, use_cache=True)
    if temperature > 0:
        options["temperature"] = temperature
    return options


def _llava_batch(samples, finder, model, tokenizer, processor, args):
    image_token = DEFAULT_IMAGE_TOKEN
    if getattr(model.config, "mm_use_im_start_end", False):
        image_token = DEFAULT_IM_START_TOKEN + image_token + DEFAULT_IM_END_TOKEN
    ids, images = [], []
    for row in samples:
        conv = conv_templates[args.conv_mode].copy()
        conv.append_message(conv.roles[0], image_token + "\n" + row["text"])
        conv.append_message(conv.roles[1], None)
        ids.append(tokenizer_image_token(conv.get_prompt(), tokenizer, return_tensors="pt"))
        image = _read_image(finder, row["image"])
        images.append(process_images([image], processor, model.config)[0])

    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    width = max(map(len, ids))
    input_ids = torch.full((len(ids), width), pad, dtype=torch.long)
    mask = torch.zeros_like(input_ids)
    for i, tokens in enumerate(ids):
        input_ids[i, -len(tokens):] = tokens
        mask[i, -len(tokens):] = 1
    vision = next(model.get_vision_tower().parameters())
    outputs = model.generate(
        input_ids=input_ids.to(model.device), attention_mask=mask.to(model.device),
        images=torch.stack(images).to(vision.device, dtype=vision.dtype),
        top_p=None, **_generation_options(args.temperature),
    )
    return [(row["text"], tokenizer.decode(tokens[width:], skip_special_tokens=True).strip())
            for row, tokens in zip(samples, outputs, strict=True)]


def _qwen_batch(samples, finder, model, tokenizer, processor, args):
    prompts, messages = [], []
    for row in samples:
        prompt = row["text"].replace("<image>", "").strip()
        prompts.append(prompt)
        names = row.get("image") or []
        if isinstance(names, str):
            names = [names]
        content = [{"type": "image", "image": _read_image(finder, name)} for name in names]
        content.append({"type": "text", "text": prompt})
        messages.append([{"role": "user", "content": content}])
    if len(samples) > 1:
        tokenizer.padding_side = "left"
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, padding=True,
        return_dict=True, return_tensors="pt",
    ).to(model.device)
    outputs = model.generate(**inputs, **_generation_options(args.temperature))
    texts = processor.batch_decode(outputs[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    return [(prompt, text.strip()) for prompt, text in zip(prompts, texts, strict=True)]


def _shard(rows, rank, size):
    # Keep test-file order. The original caption scorer assigns image IDs by position.
    width = (len(rows) + size - 1) // size
    return rows[rank * width:(rank + 1) * width]


@torch.inference_mode()
def _worker(rank, gpus, checkpoint, paths, jobs, args):
    import shortuuid

    torch.set_num_threads(args.cpu_threads)
    device = torch.device("cuda", gpus[rank])
    torch.cuda.set_device(device)
    model = load_checkpoint(checkpoint, args.backbone, paths, device)
    generate = _qwen_batch if args.backbone == "qwen3vl" else _llava_batch
    batch_size = args.batch_size
    for job in jobs:
        finder = ImageFinder(job["image_folder"])
        with open(job["test_data_path"], encoding="utf-8") as f:
            questions = json.load(f)
        if not questions:
            raise ValueError(f"Empty test file: {job['test_data_path']}")
        rows = _shard(questions, rank, len(gpus))
        with (job["scratch"] / f"{rank}.jsonl").open("w", encoding="utf-8") as stream:
            for start in tqdm(range(0, len(rows), batch_size), desc=job["name"], disable=rank != 0):
                batch = rows[start:start + batch_size]
                answers = generate(batch, finder, *model, args)
                for row, (prompt, text) in zip(batch, answers, strict=True):
                    record = dict(question_id=row["question_id"], prompt=prompt, text=text,
                                  answer_id=shortuuid.uuid(), model_id=checkpoint.name, metadata={})
                    stream.write(json.dumps(record, ensure_ascii=False) + "\n")


def _merge(job, size):
    """Publish predictions only after all GPU workers finish successfully."""
    merged = job["scratch"] / "merge.jsonl"
    with merged.open("wb") as output:
        for rank in range(size):
            with (job["scratch"] / f"{rank}.jsonl").open("rb") as part:
                shutil.copyfileobj(part, output)
    merged.replace(job["predictions"])


def predict(checkpoint, paths, jobs, gpus, args):
    if max(gpus) >= torch.cuda.device_count():
        raise ValueError(f"Requested GPU IDs {gpus}, found {torch.cuda.device_count()} visible GPUs.")
    with ExitStack() as stack:
        prepared = []
        for job in jobs:
            job["output"].mkdir(parents=True, exist_ok=True)
            scratch = stack.enter_context(TemporaryDirectory(dir=job["output"]))
            prepared.append(dict(job, scratch=Path(scratch)))
        worker_args = (gpus, checkpoint, paths, prepared, args)
        if len(gpus) == 1:
            _worker(0, *worker_args)
        else:
            torch.multiprocessing.spawn(_worker, args=worker_args, nprocs=len(gpus))
        for job in prepared:
            _merge(job, len(gpus))
