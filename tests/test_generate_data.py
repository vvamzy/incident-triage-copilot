from pathlib import Path

import pandas as pd

from src.generate_data import COLUMNS, generate_records, stratified_split, write_splits
from src.taxonomy import TRIAGE_LABELS


def test_generation_is_deterministic() -> None:
    first = generate_records(120, seed=7)
    second = generate_records(120, seed=7)
    assert first == second
    assert len({str(r["id"]) for r in first}) == 120
    assert all(r["source"] == "synthetic" for r in first)


def test_stratified_split_preserves_labels() -> None:
    splits = stratified_split(generate_records(300, seed=1), seed=1)
    assert set(splits) == {"train", "validation", "test"}
    assert all(len(rows) > 0 for rows in splits.values())
    all_rows = [row for rows in splits.values() for row in rows]
    assert len(all_rows) == 300
    assert len({str(r["id"]) for r in all_rows}) == 300
    assert set(str(r["triage_label"]) for r in all_rows) <= set(TRIAGE_LABELS)
    val_ids = {str(r["id"]) for r in splits["validation"]}
    test_ids = {str(r["id"]) for r in splits["test"]}
    assert val_ids.isdisjoint(test_ids)


def test_write_splits(tmp_path: Path) -> None:
    records = generate_records(300, seed=3)
    stats = write_splits(records, tmp_path, seed=3)
    assert stats["num_samples"] == 300
    assert stats["seed"] == 3
    assert stats["splits"]["train"] + stats["splits"]["validation"] + stats["splits"]["test"] == 300
    for name in ("train", "validation", "test"):
        df = pd.read_parquet(tmp_path / f"{name}.parquet")
        assert list(df.columns) == list(COLUMNS)
    assert (tmp_path / "split_stats.json").is_file()
