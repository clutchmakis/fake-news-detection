import json

import pandas as pd

from fake_news_detection.cli import main
from fake_news_detection.data import deduplicate_texts, stratified_group_split


def test_deduplication_and_group_split(tmp_path, capsys):
    raw = pd.DataFrame(
        {
            "text": [" Same  story ", "same story", "conflict", "CONFLICT", "real one", "fake one"],
            "label": [0, 0, 0, 1, 0, 1],
            "source": ["test"] * 6,
        }
    )
    cleaned, stats = deduplicate_texts(raw)
    assert cleaned["text"].tolist() == ["Same story", "real one", "fake one"]
    assert stats["duplicate_rows_removed"] == 1
    assert stats["conflicting_rows_removed"] == 2

    grouped = pd.DataFrame(
        {
            "text": [f"story-{index}" for index in range(8)],
            "label": [0, 0, 0, 0, 1, 1, 1, 1],
            "group_id": ["a", "a", "b", "c", "d", "d", "e", "f"],
        }
    )
    train, test = stratified_group_split(grouped, test_size=0.5, seed=7)
    assert set(train.group_id).isdisjoint(test.group_id)
    assert set(train.label) == set(test.label) == {0, 1}

    isot = tmp_path / "isot"
    isot.mkdir()
    pd.DataFrame({"text": [f"real {index}" for index in range(6)]}).to_csv(
        isot / "True.csv", index=False
    )
    pd.DataFrame({"text": [f"fake {index}" for index in range(6)]}).to_csv(
        isot / "Fake.csv", index=False
    )
    output = tmp_path / "prepared"
    main(["prepare", "--isot-dir", str(isot), "--output-dir", str(output)])
    assert {"all.csv", "train.csv", "test.csv", "manifest.json"} <= {
        path.name for path in output.iterdir()
    }
    assert json.loads(capsys.readouterr().out)["rows"]["all"] == 12
