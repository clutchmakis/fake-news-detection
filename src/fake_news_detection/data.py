from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


def normalize_text(value: object) -> str:
    """Normalize text only for duplicate detection; retain the cleaned original for training."""
    return re.sub(r"\s+", " ", str(value)).strip().casefold()


def deduplicate_texts(frame: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Drop empty text, conflicting duplicates, then repeated examples."""
    required = {"text", "label"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Dataset needs columns {sorted(required)}")

    data = frame.copy()
    data["text"] = (
        data["text"].fillna("").astype(str).str.replace(r"\s+", " ", regex=True).str.strip()
    )
    empty = data["text"].eq("")
    data = data.loc[~empty].copy()
    data["text_key"] = data["text"].map(normalize_text)

    label_counts = data.groupby("text_key")["label"].nunique()
    conflicting_keys = label_counts[label_counts > 1].index
    conflict = data["text_key"].isin(conflicting_keys)
    removed_conflicts = int(conflict.sum())
    data = data.loc[~conflict].copy()
    before = len(data)
    data = data.drop_duplicates("text_key", keep="first")
    data["group_id"] = data["text_key"].map(
        lambda text: hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
    )

    stats = {
        "input_rows": int(len(frame)),
        "empty_rows_removed": int(empty.sum()),
        "conflicting_rows_removed": removed_conflicts,
        "duplicate_rows_removed": int(before - len(data)),
        "output_rows": int(len(data)),
    }
    return data.drop(columns="text_key").reset_index(drop=True), stats


def _label(value: object) -> int:
    if isinstance(value, str):
        normalized = value.strip().casefold()
        if normalized in {"fake", "false", "pants-fire", "barely-true", "mostly-false"}:
            return 1
        if normalized in {"real", "true", "mostly-true", "half-true"}:
            return 0
    number = int(value)
    if number not in {0, 1}:
        raise ValueError(f"Expected a binary label, got {value!r}")
    return number


def _read_csv(path: Path, source: str, forced_label: int | None = None) -> pd.DataFrame:
    frame = pd.read_csv(path)
    text_column = next(
        (name for name in ("text", "content", "statement", "rewritten_text") if name in frame),
        None,
    )
    if text_column is None:
        raise ValueError(f"{path} has no supported text column")
    if forced_label is None:
        label_column = next(
            (name for name in ("label", "det_fake_label", "real_or_fake") if name in frame), None
        )
        if label_column is None:
            raise ValueError(f"{path} has no supported label column")
        labels = frame[label_column].map(_label)
    else:
        labels = forced_label
    return pd.DataFrame({"text": frame[text_column], "label": labels, "source": source})


def _csv_files(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    files = sorted(path.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {path}")
    return files


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stratified_group_split(
    frame: pd.DataFrame, test_size: float = 0.2, seed: int = 3407
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split group IDs once while preserving their binary-label distribution."""
    conflicts = frame.groupby("group_id")["label"].nunique()
    if (conflicts > 1).any():
        raise ValueError("A group cannot contain conflicting labels")
    groups = frame[["group_id", "label"]].drop_duplicates("group_id")
    train_groups, test_groups = train_test_split(
        groups["group_id"], test_size=test_size, random_state=seed, stratify=groups["label"]
    )
    train_ids, test_ids = set(train_groups), set(test_groups)
    train = frame[frame["group_id"].isin(train_ids)]
    test = frame[frame["group_id"].isin(test_ids)]
    return train.reset_index(drop=True), test.reset_index(drop=True)


def prepare_datasets(
    isot_dir: Path,
    output_dir: Path,
    vlpfn: Path | None = None,
    nyt: Path | None = None,
    scientific: Path | None = None,
    test_size: float = 0.2,
    seed: int = 3407,
) -> dict[str, object]:
    """Prepare a deduplicated, stratified train/test split from explicit source paths."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")

    true_path, fake_path = isot_dir / "True.csv", isot_dir / "Fake.csv"
    inputs = [true_path, fake_path]
    frames = [
        _read_csv(true_path, "ISOT", forced_label=0),
        _read_csv(fake_path, "ISOT", forced_label=1),
    ]
    for source_path, source_name in (
        (vlpfn, "VLPFN"),
        (nyt, "NYT-style"),
        (scientific, "scientific-style"),
    ):
        if source_path is None:
            continue
        for csv_path in _csv_files(source_path):
            inputs.append(csv_path)
            frames.append(_read_csv(csv_path, source_name))

    cleaned, deduplication = deduplicate_texts(pd.concat(frames, ignore_index=True))
    if cleaned["label"].nunique() != 2:
        raise ValueError("Prepared data must contain both labels")

    train, test = stratified_group_split(cleaned, test_size, seed)
    output_dir.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(output_dir / "all.csv", index=False)
    train.reset_index(drop=True).to_csv(output_dir / "train.csv", index=False)
    test.reset_index(drop=True).to_csv(output_dir / "test.csv", index=False)

    manifest: dict[str, object] = {
        "seed": seed,
        "test_size": test_size,
        "rows": {"all": len(cleaned), "train": len(train), "test": len(test)},
        "labels": {str(key): int(value) for key, value in cleaned["label"].value_counts().items()},
        "sources": {
            str(key): int(value) for key, value in cleaned["source"].value_counts().items()
        },
        "deduplication": deduplication,
        "input_files": {str(path.resolve()): _sha256(path) for path in inputs},
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
