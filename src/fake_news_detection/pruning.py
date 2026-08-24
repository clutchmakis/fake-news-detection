from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from transformers import DataCollatorWithPadding, Trainer, TrainingArguments

from .experiments import _dataset, classification_metrics, load_merged_or_adapter, set_seed


def prunable_parameters(model) -> list[tuple[str, nn.Parameter]]:
    """All matrix/tensor weights; biases, LayerNorm scales, and other vectors are excluded."""
    return [(name, parameter) for name, parameter in model.named_parameters() if parameter.ndim > 1]


def sparsity_report(
    model, requested_sparsity: float | None = None
) -> dict[str, float | int | None]:
    all_parameters = list(model.parameters())
    prunable = prunable_parameters(model)
    total = sum(parameter.numel() for parameter in all_parameters)
    total_zero = sum(torch.count_nonzero(parameter == 0).item() for parameter in all_parameters)
    prunable_total = sum(parameter.numel() for _, parameter in prunable)
    prunable_zero = sum(torch.count_nonzero(parameter == 0).item() for _, parameter in prunable)
    return {
        "total_parameters": total,
        "prunable_parameters": prunable_total,
        "requested_sparsity": requested_sparsity,
        "prunable_zero_parameters": prunable_zero,
        "achieved_prunable_sparsity": prunable_zero / prunable_total,
        "overall_zero_percentage": 100 * total_zero / total,
    }


def collect_activation_means(
    model,
    tokenizer,
    train_csv: Path,
    samples: int = 128,
    batch_size: int = 8,
    max_length: int = 512,
    seed: int = 3407,
) -> tuple[dict[str, torch.Tensor], int]:
    """Collect mean absolute linear-layer inputs from a reproducible training sample."""
    frame = pd.read_csv(train_csv)
    sample = frame.sample(n=min(samples, len(frame)), random_state=seed)
    sums: dict[str, torch.Tensor] = {}
    counts: dict[str, int] = {}
    current_mask: torch.Tensor | None = None
    handles = []

    def hook(name: str):
        def capture(module, inputs, _output):
            values = inputs[0].detach()
            if values.shape[-1] != module.in_features:
                return
            if values.ndim == 3 and current_mask is not None:
                selected = values[current_mask.bool()]
            else:
                selected = values.reshape(-1, values.shape[-1])
            if selected.numel() == 0:
                return
            sums[name] = (
                sums.get(name, torch.zeros(module.in_features)) + selected.abs().sum(0).cpu()
            )
            counts[name] = counts.get(name, 0) + selected.shape[0]

        return capture

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            handles.append(module.register_forward_hook(hook(name)))

    device = next(model.parameters()).device
    model.eval()
    try:
        with torch.no_grad():
            for start in range(0, len(sample), batch_size):
                texts = sample["text"].iloc[start : start + batch_size].astype(str).tolist()
                encoded = tokenizer(
                    texts,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
                current_mask = encoded["attention_mask"].to(device)
                model(**{name: value.to(device) for name, value in encoded.items()})
    finally:
        for handle in handles:
            handle.remove()

    return {name: values / counts[name] for name, values in sums.items()}, len(sample)


def detect_superweights(
    model,
    activation_means: dict[str, torch.Tensor],
    per_layer: int = 3,
) -> tuple[dict[str, set[int]], list[dict[str, object]]]:
    """Protect the highest activation-weight products in each linear layer."""
    protected: dict[str, set[int]] = {}
    records = []
    for module_name, module in model.named_modules():
        if not isinstance(module, nn.Linear) or module_name not in activation_means:
            continue
        scores = module.weight.detach().abs().cpu() * activation_means[module_name].unsqueeze(0)
        count = min(per_layer, scores.numel())
        values, indices = torch.topk(scores.flatten(), count)
        parameter_name = f"{module_name}.weight"
        protected[parameter_name] = set(indices.tolist())
        for value, index in zip(values.tolist(), indices.tolist(), strict=True):
            row, column = divmod(index, scores.shape[1])
            records.append({"layer": parameter_name, "row": row, "column": column, "score": value})
    return protected, records


def _score(
    name: str,
    parameter: nn.Parameter,
    activation_means: dict[str, torch.Tensor] | None,
) -> torch.Tensor:
    score = parameter.detach().abs().cpu()
    module_name = name.removesuffix(".weight")
    if activation_means and module_name in activation_means and score.ndim == 2:
        score = score * activation_means[module_name].unsqueeze(0)
    return score


def prune_to_sparsity(
    model,
    target_sparsity: float,
    activation_means: dict[str, torch.Tensor] | None = None,
    protected: dict[str, set[int]] | None = None,
) -> dict[str, float | int | None]:
    """Incrementally zero the globally lowest-scoring whole-model weights."""
    if not 0 <= target_sparsity <= 1:
        raise ValueError("target_sparsity must be between 0 and 1")
    parameters = prunable_parameters(model)
    total = sum(parameter.numel() for _, parameter in parameters)
    current = sum(torch.count_nonzero(parameter == 0).item() for _, parameter in parameters)
    to_prune = max(0, int(total * target_sparsity) - current)
    scored: list[tuple[str, nn.Parameter, torch.Tensor]] = []
    protected = protected or {}

    for name, parameter in parameters:
        scores = _score(name, parameter, activation_means).flatten()
        scores[parameter.detach().cpu().flatten() == 0] = torch.inf
        if name in protected:
            scores[list(protected[name])] = torch.inf
        scored.append((name, parameter, scores))

    available = sum(torch.isfinite(scores).sum().item() for _, _, scores in scored)
    to_prune = min(to_prune, available)
    if to_prune:
        threshold = torch.kthvalue(torch.cat([scores for _, _, scores in scored]), to_prune).values
        remaining = to_prune
        with torch.no_grad():
            for _, parameter, scores in scored:
                mask = scores < threshold
                equal = torch.nonzero(scores == threshold).flatten()
                needed = remaining - int(mask.sum())
                if needed > 0:
                    mask[equal[:needed]] = True
                remaining -= int(mask.sum())
                parameter.view(-1)[mask.to(parameter.device)] = 0
                if remaining == 0:
                    break
    return sparsity_report(model, target_sparsity)


def _evaluate_loaded(model, tokenizer, data_csv: Path, batch_size: int, max_length: int):
    frame = pd.read_csv(data_csv)
    dataset = _dataset(frame, tokenizer, max_length)
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=".evaluation", per_device_eval_batch_size=batch_size, report_to=[]
        ),
        eval_dataset=dataset,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
    )
    prediction = trainer.predict(dataset)
    return classification_metrics(prediction.label_ids, prediction.predictions)


def run_pruning(
    checkpoint: Path,
    test_csv: Path,
    output_dir: Path,
    method: str,
    sparsities: list[float],
    train_csv: Path | None = None,
    superweight_samples: int = 128,
    superweights_per_layer: int = 3,
    batch_size: int = 32,
    max_length: int = 512,
    seed: int = 3407,
    base_model: str | None = None,
) -> list[dict[str, object]]:
    if method not in {"magnitude", "superweights"}:
        raise ValueError("method must be magnitude or superweights")
    if sorted(sparsities) != sparsities or len(set(sparsities)) != len(sparsities):
        raise ValueError("sparsities must be unique and increasing")
    if method == "superweights" and train_csv is None:
        raise ValueError("superweight pruning requires --train-csv")

    set_seed(seed)
    model, tokenizer = load_merged_or_adapter(checkpoint, base_model)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    activation_means = None
    protected: dict[str, set[int]] = {}
    records: list[dict[str, object]] = []
    sample_count = 0
    output_dir.mkdir(parents=True, exist_ok=True)

    if method == "superweights":
        activation_means, sample_count = collect_activation_means(
            model, tokenizer, train_csv, superweight_samples, batch_size, max_length, seed
        )
        protected, records = detect_superweights(model, activation_means, superweights_per_layer)
        manifest_path = train_csv.parent / "manifest.json"
        manifest_hash = (
            hashlib.sha256(manifest_path.read_bytes()).hexdigest()
            if manifest_path.exists()
            else None
        )
        (output_dir / "superweights.json").write_text(
            json.dumps(
                {
                    "sample_count": sample_count,
                    "seed": seed,
                    "training_data_sha256": hashlib.sha256(train_csv.read_bytes()).hexdigest(),
                    "dataset_manifest_sha256": manifest_hash,
                    "scope": "linear weights; other model tensors use magnitude scores",
                    "superweights_per_layer": superweights_per_layer,
                    "weights": records,
                },
                indent=2,
            )
            + "\n"
        )

    results = []
    for sparsity in sparsities:
        report = prune_to_sparsity(model, sparsity, activation_means, protected)
        metrics = _evaluate_loaded(model, tokenizer, test_csv, batch_size, max_length)
        stage = output_dir / f"{int(round(sparsity * 100)):02d}-percent"
        stage.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(stage / "checkpoint", safe_serialization=True)
        tokenizer.save_pretrained(stage / "checkpoint")
        masks = {
            name: parameter.detach().eq(0).cpu() for name, parameter in prunable_parameters(model)
        }
        torch.save(masks, stage / "pruning_masks.pt")
        result: dict[str, object] = {"method": method, **report, "metrics": metrics}
        (stage / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
        results.append(result)
    (output_dir / "pruning-summary.json").write_text(json.dumps(results, indent=2) + "\n")
    return results
