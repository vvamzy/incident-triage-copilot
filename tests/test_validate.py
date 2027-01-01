from pathlib import Path

import pandas as pd
import pytest

from src.generate_data import COLUMNS, generate_records, write_splits
from src.validate import ValidationError, find_secrets, validate_data_dir, validate_records


def test_validate_records_accepts_generated_data() -> None:
    stats = validate_records(generate_records(120, seed=11))
    assert stats["rows"] == 120
    assert stats["unique_ids"] == 120


def test_validate_data_dir(tmp_path: Path) -> None:
    write_splits(generate_records(300, seed=5), tmp_path)
    summary = validate_data_dir(tmp_path)
    assert set(summary) == {"train", "validation", "test"}


def test_validation_rejects_secrets_and_bad_labels() -> None:
    row = dict(generate_records(1, seed=2)[0])
    assert find_secrets("token=hf_" + "A" * 30) == ["huggingface token"]
    assert find_secrets("openssl key: -----BEGIN PRIVATE KEY-----") == ["private key"]
    assert find_secrets("normal log line without secrets") == []

    bad_secret = dict(row, log_snippet="ERROR failed with hf_" + "B" * 30)
    with pytest.raises(ValidationError, match="suspected secret"):
        validate_records([bad_secret])

    bad_label = dict(row, triage_label="critical::unknown_cause")
    with pytest.raises(ValidationError, match="Invalid triage label"):
        validate_records([bad_label])

    bad_runbook = dict(row, runbook_id="RB-WRONG")
    with pytest.raises(ValidationError, match="runbook_id"):
        validate_records([bad_runbook])

    missing_col = {k: v for k, v in row.items() if k != "source"}
    with pytest.raises(ValidationError, match="missing columns"):
        validate_records([missing_col])


def test_validation_rejects_overlapping_splits(tmp_path: Path) -> None:
    write_splits(generate_records(300, seed=9), tmp_path)
    train = pd.read_parquet(tmp_path / "train.parquet")
    val = pd.read_parquet(tmp_path / "validation.parquet")
    val.iloc[0, val.columns.get_loc("id")] = train.iloc[0]["id"]
    val.to_parquet(tmp_path / "validation.parquet", index=False)
    with pytest.raises(ValidationError, match="shares 1 ids"):
        validate_data_dir(tmp_path)
    assert "id" in COLUMNS
