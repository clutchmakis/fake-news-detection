from __future__ import annotations

import argparse
import json
from pathlib import Path


def _path(value: str) -> Path:
    return Path(value).expanduser()


def _training_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--train-csv", type=_path, required=True)
    parser.add_argument("--output-dir", type=_path, required=True)
    parser.add_argument("--model", default="FacebookAI/xlm-roberta-base")
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--seed", type=int, default=3407)


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="fake-news-detection")
    commands = root.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare", help="prepare and split source datasets")
    prepare.add_argument("--isot-dir", type=_path, required=True)
    prepare.add_argument("--vlpfn", type=_path)
    prepare.add_argument("--nyt", type=_path)
    prepare.add_argument("--scientific", type=_path)
    prepare.add_argument("--output-dir", type=_path, default=Path("data"))
    prepare.add_argument("--test-size", type=float, default=0.2)
    prepare.add_argument("--seed", type=int, default=3407)

    train = commands.add_parser("train", help="LoRA fine-tune and merge XLM-RoBERTa")
    _training_arguments(train)
    train.add_argument("--validation-size", type=float, default=0.1)

    cross_validation = commands.add_parser("cross-validate", help="run group-aware folds")
    _training_arguments(cross_validation)
    cross_validation.add_argument("--folds", type=int, default=5)

    evaluate = commands.add_parser("evaluate", help="evaluate a merged checkpoint")
    evaluate.add_argument("--checkpoint", type=_path, required=True)
    evaluate.add_argument("--data-csv", type=_path, required=True)
    evaluate.add_argument("--output", type=_path)
    evaluate.add_argument("--batch-size", type=int, default=32)
    evaluate.add_argument("--max-length", type=int, default=512)

    pruning = commands.add_parser("prune", help="incrementally zero whole-model weights")
    pruning.add_argument("--checkpoint", type=_path, required=True)
    pruning.add_argument("--test-csv", type=_path, required=True)
    pruning.add_argument("--train-csv", type=_path)
    pruning.add_argument("--output-dir", type=_path, required=True)
    pruning.add_argument("--method", choices=("magnitude", "superweights"), required=True)
    pruning.add_argument(
        "--sparsities", type=float, nargs="+", default=[value / 10 for value in range(1, 10)]
    )
    pruning.add_argument("--superweight-samples", type=int, default=128)
    pruning.add_argument("--superweights-per-layer", type=int, default=3)
    pruning.add_argument("--batch-size", type=int, default=32)
    pruning.add_argument("--max-length", type=int, default=512)
    pruning.add_argument("--seed", type=int, default=3407)
    pruning.add_argument("--base-model")

    liar = commands.add_parser("evaluate-liar", help="run supplemental LIAR evaluation")
    liar.add_argument("--checkpoint", type=_path, required=True)
    liar.add_argument("--output", type=_path)
    liar.add_argument("--split", default="test")
    return root


def main(argv: list[str] | None = None) -> None:
    args = parser().parse_args(argv)
    options = vars(args).copy()
    command = options.pop("command")

    if command == "prepare":
        from .data import prepare_datasets

        result = prepare_datasets(**options)
    elif command == "train":
        from .experiments import train_model

        options["model_name"] = options.pop("model")
        result = train_model(**options)
    elif command == "cross-validate":
        from .experiments import cross_validate

        options["model_name"] = options.pop("model")
        result = cross_validate(**options)
    elif command == "evaluate":
        from .experiments import evaluate_model

        result = evaluate_model(**options)
    elif command == "evaluate-liar":
        from .experiments import evaluate_liar

        result = evaluate_liar(**options)
    else:
        from .pruning import run_pruning

        result = run_pruning(**options)
    print(json.dumps(result, indent=2))
