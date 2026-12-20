"""Ordered UCIT tasks and the original 3,000-example evaluation splits."""
from ..paths.common import local_path

UCIT_ROOT = local_path("NOFT_UCIT_ROOT", "datasets/UCIT")

_TASKS = (
    ("ImageNet-R", "ImageNet-R/train.json"),
    ("ArxivQA", "ArxivQA/train_4w.json"),
    ("Vizcap", "VizWiz/train.json"),
    ("IconQA", "IconQA/train.json"),
    ("CLEVR", "CLEVR/train_4w.json"),
    ("Flickr30k", "Flickr30k/train_brief_4w.json"),
)


def _task(task_id, name, filename):
    folder = f"{UCIT_ROOT}/{filename.split('/')[0]}"
    annotation = "val_coco_type_3000.json" if name in ("Vizcap", "Flickr30k") else "test_3000.json"
    return {
        "cur_task": task_id,
        "name": name,
        "train_data_path": f"{UCIT_ROOT}/{filename}",
        "test_data_path": f"{folder}/test_3000.json",
        "eval_annotation_path": f"{folder}/{annotation}",
        "image_folder": UCIT_ROOT,
    }


UCIT_TASKS = [_task(i, name, filename) for i, (name, filename) in enumerate(_TASKS)]
