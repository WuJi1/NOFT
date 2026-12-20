"""Ordered tasks shared by training and evaluation."""
from .UCIT import UCIT_TASKS
from .TriGap import TRIGAP_TASKS

BENCHMARKS = {"ucit": UCIT_TASKS, "trigap": TRIGAP_TASKS}
BENCHMARK_TASK_NUM = {name: len(tasks) for name, tasks in BENCHMARKS.items()}
