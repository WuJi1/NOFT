"""Run the UCIT and TriGap subset of the Prism evaluation registry."""
import argparse
from pathlib import Path

from .eval_default import EvaluatorRegistry, ensure_dir


def build_registry() -> EvaluatorRegistry:
    registry = EvaluatorRegistry()
    from .eval_ucit import (
        ImageNetREvaluator,
        ArxivQAEvaluator,
        IconQAEvaluator,
        CLEVREvaluator,
        Flickr30kEvaluator,
        VizcapEvaluator,
        ChartQAEvaluator,
        DocVQAEvaluator,
        InfographicVQAEvaluator,
        PMCVQAEvaluator,
        RoadsideEvaluator,
        ChemVQAEvaluator,
        FloodNetVQAEvaluator,
    )
    registry.register(ImageNetREvaluator())
    registry.register(ArxivQAEvaluator())
    registry.register(IconQAEvaluator())
    registry.register(CLEVREvaluator())
    registry.register(Flickr30kEvaluator())
    registry.register(VizcapEvaluator())
    registry.register(ChartQAEvaluator())
    registry.register(DocVQAEvaluator())
    registry.register(InfographicVQAEvaluator())
    registry.register(PMCVQAEvaluator())
    registry.register(RoadsideEvaluator())
    registry.register(ChemVQAEvaluator())
    registry.register(FloodNetVQAEvaluator())

    return registry


def build_parser(registry: EvaluatorRegistry) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Score UCIT and TriGap predictions")
    subparsers = parser.add_subparsers(dest="task", required=True)
    registry.add_subparsers(subparsers)
    return parser


def main(argv=None) -> None:
    registry = build_registry()
    parser = build_parser(registry)
    args = parser.parse_args(argv)
    if args.output_dir is None:
        args.output_dir = str(Path(args.result_file).resolve().parent)
    ensure_dir(args.output_dir)
    registry.run(args)


if __name__ == "__main__":
    main()
