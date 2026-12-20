"""Ordered TriGap tasks and their original test annotations."""
from ..paths.common import local_path

TRIGAP_ROOT = local_path("NOFT_TRIGAP_ROOT", "datasets/TriGap")

_TASKS = (
    "PMCVQA", "DocVQA", "ChartQA", "IconQA", "InfographicVQA",
    "ArxivQA", "Roadside", "ChemVQA", "FloodNetVQA", "CLEVR",
)
TRIGAP_TASKS = [
    {
        "cur_task": task_id,
        "name": name,
        "train_data_path": f"{TRIGAP_ROOT}/instructions/{name}/train.json",
        "test_data_path": f"{TRIGAP_ROOT}/instructions/{name}/test.json",
        "eval_annotation_path": f"{TRIGAP_ROOT}/instructions/{name}/test.json",
        "image_folder": f"{TRIGAP_ROOT}/images",
    }
    for task_id, name in enumerate(_TASKS)
]
