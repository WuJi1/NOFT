"""Prism file readers and evaluator registry for the released benchmarks."""
import os
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

import json


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def load_jsonl(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def ensure_dir(path: Optional[str]) -> None:
    if path:
        os.makedirs(path, exist_ok=True)


def write_text_result(output_dir: Optional[str], content: str) -> None:
    if not output_dir:
        return
    ensure_dir(output_dir)
    output_file = os.path.join(output_dir, "Result.text")
    with open(output_file, "w", encoding="utf-8") as file:
        file.write(content)


class BaseEvaluator(ABC):
    name: str = ""
    help_text: str = ""

    @abstractmethod
    def add_arguments(self, parser: Any) -> None:
        pass

    @abstractmethod
    def evaluate(self, args: Any) -> Dict[str, Any]:
        pass


class EvaluatorRegistry:
    def __init__(self) -> None:
        self._evaluators: Dict[str, BaseEvaluator] = {}

    def register(self, evaluator: BaseEvaluator) -> None:
        if evaluator.name in self._evaluators:
            raise ValueError(f"Evaluator already registered: {evaluator.name}")
        self._evaluators[evaluator.name] = evaluator

    def add_subparsers(self, subparsers: Any) -> None:
        for name, evaluator in self._evaluators.items():
            parser = subparsers.add_parser(name, help=evaluator.help_text)
            evaluator.add_arguments(parser)

    def run(self, args: Any) -> Dict[str, Any]:
        task = getattr(args, "task", None)
        if task not in self._evaluators:
            raise ValueError(f"Unsupported task: {task}")
        return self._evaluators[task].evaluate(args)

    def tasks(self) -> List[str]:
        return list(self._evaluators.keys())
