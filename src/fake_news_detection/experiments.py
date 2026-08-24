from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from datasets import Dataset, load_dataset
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def classification_metrics(labels: np.ndarray, logits: np.ndarray) -> dict[str, float]:
    predictions = logits.argmax(axis=-1)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="weighted", zero_division=0
    )
    probabilities = torch.softmax(torch.as_tensor(logits), dim=-1)
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "confidence": float(probabilities.max(dim=-1).values.mean()),
    }


def _dataset(frame: pd.DataFrame, tokenizer, max_length: int) -> Dataset:
    dataset = Dataset.from_pandas(frame.reset_index(drop=True), preserve_index=False)
    remove = [name for name in dataset.column_names if name not in {"label", "text"}]
    dataset = dataset.remove_columns(remove)
    return dataset.map(
        lambda batch: tokenizer(batch["text"], truncation=True, max_length=max_length),
        batched=True,
        remove_columns=["text"],
    )


def _trainer(
    model,
    tokenizer,
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
    output_dir: Path,
    epochs: float,
    batch_size: int,
    learning_rate: float,
    max_length: int,
    seed: int,
) -> Trainer:
    training = _dataset(train_frame, tokenizer, max_length)
    validation = _dataset(validation_frame, tokenizer, max_length)
    return Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(output_dir / "trainer"),
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            learning_rate=learning_rate,
            weight_decay=0.01,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            greater_is_better=True,
            logging_strategy="steps",
            logging_steps=50,
            report_to="tensorboard",
            seed=seed,
        ),
        train_dataset=training,
        eval_dataset=validation,
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=lambda result: classification_metrics(result.label_ids, result.predictions),
    )


def train_model(
    train_csv: Path,
    output_dir: Path,
    validation_csv: Path | None = None,
    model_name: str = "FacebookAI/xlm-roberta-base",
    validation_size: float = 0.1,
    epochs: float = 3,
    batch_size: int = 16,
    learning_rate: float = 2e-5,
    max_length: int = 512,
    seed: int = 3407,
) -> dict[str, float]:
    """Fine-tune XLM-RoBERTa with the paper's LoRA configuration and merge it."""
    set_seed(seed)
    frame = pd.read_csv(train_csv)
    if validation_csv:
        train_frame, validation_frame = frame, pd.read_csv(validation_csv)
    else:
        train_frame, validation_frame = train_test_split(
            frame,
            test_size=validation_size,
            random_state=seed,
            stratify=frame["label"],
        )
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    base = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    model = get_peft_model(
        base,
        LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=8,
            lora_alpha=16,
            lora_dropout=0.3,
            target_modules=["query", "value"],
        ),
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    trainer = _trainer(
        model,
        tokenizer,
        train_frame,
        validation_frame,
        output_dir,
        epochs,
        batch_size,
        learning_rate,
        max_length,
        seed,
    )
    trainer.train()
    metrics = {key.removeprefix("eval_"): value for key, value in trainer.evaluate().items()}
    model.save_pretrained(output_dir / "adapter")
    merged = model.merge_and_unload()
    merged.save_pretrained(output_dir / "merged", safe_serialization=True)
    tokenizer.save_pretrained(output_dir / "merged")
    run = {
        "model": model_name,
        "lora": {"rank": 8, "alpha": 16, "dropout": 0.3, "targets": ["query", "value"]},
        "seed": seed,
        "train_csv": str(train_csv.resolve()),
        "metrics": metrics,
    }
    (output_dir / "run.json").write_text(json.dumps(run, indent=2) + "\n")
    return metrics


def cross_validate(
    train_csv: Path,
    output_dir: Path,
    folds: int = 5,
    **train_options,
) -> list[dict[str, float]]:
    """Run stratified group cross-validation using each text hash as its group."""
    frame = pd.read_csv(train_csv)
    groups = frame.get("group_id", frame["text"].astype(str))
    splitter = StratifiedGroupKFold(
        n_splits=folds, shuffle=True, random_state=train_options.get("seed", 3407)
    )
    results = []
    output_dir.mkdir(parents=True, exist_ok=True)
    for fold, (train_index, validation_index) in enumerate(
        splitter.split(frame, frame["label"], groups), 1
    ):
        fold_dir = output_dir / f"fold-{fold}"
        fold_train = fold_dir / "train.csv"
        fold_validation = fold_dir / "validation.csv"
        fold_dir.mkdir(parents=True, exist_ok=True)
        frame.iloc[train_index].to_csv(fold_train, index=False)
        frame.iloc[validation_index].to_csv(fold_validation, index=False)
        metrics = train_model(fold_train, fold_dir, validation_csv=fold_validation, **train_options)
        metrics["fold"] = fold
        results.append(metrics)
    (output_dir / "cross-validation.json").write_text(json.dumps(results, indent=2) + "\n")
    return results


def evaluate_model(
    checkpoint: Path,
    data_csv: Path,
    output: Path | None = None,
    batch_size: int = 32,
    max_length: int = 512,
) -> dict[str, float]:
    frame = pd.read_csv(data_csv)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint)
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=".evaluation", per_device_eval_batch_size=batch_size, report_to=[]
        ),
        eval_dataset=_dataset(frame, tokenizer, max_length),
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer),
    )
    prediction = trainer.predict(trainer.eval_dataset)
    metrics = classification_metrics(prediction.label_ids, prediction.predictions)
    if output:
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(metrics, indent=2) + "\n")
    return metrics


def evaluate_liar(
    checkpoint: Path,
    output: Path | None = None,
    split: str = "test",
) -> dict[str, float]:
    """Supplemental binary evaluation: LIAR labels 0-2 are fake and 3-5 are real."""
    liar = load_dataset("ucsbnlp/liar", split=split)
    frame = pd.DataFrame(
        {"text": liar["statement"], "label": [1 if label <= 2 else 0 for label in liar["label"]]}
    )
    temporary = Path(".liar-evaluation.csv")
    frame.to_csv(temporary, index=False)
    try:
        return evaluate_model(checkpoint, temporary, output)
    finally:
        temporary.unlink(missing_ok=True)


def load_merged_or_adapter(checkpoint: Path, base_model: str | None = None):
    """Load a merged model, or a PEFT adapter when its base model is supplied."""
    tokenizer_source = checkpoint if (checkpoint / "tokenizer_config.json").exists() else base_model
    if tokenizer_source is None:
        raise ValueError("An adapter checkpoint requires --base-model")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
    if (checkpoint / "adapter_config.json").exists():
        if base_model is None:
            raise ValueError("An adapter checkpoint requires --base-model")
        model = PeftModel.from_pretrained(
            AutoModelForSequenceClassification.from_pretrained(base_model, num_labels=2), checkpoint
        ).merge_and_unload()
    else:
        model = AutoModelForSequenceClassification.from_pretrained(checkpoint)
    return model, tokenizer
