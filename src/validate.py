"""Schema, label-consistency and secret-leak validation for generated datasets."""

from __future__ import annotations

import argparse
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from .generate_data import COLUMNS
from .taxonomy import ROOT_CAUSES, RUNBOOKS, SEVERITIES, split_label

SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("huggingface token", re.compile(r"hf_[A-Za-z0-9]{20,}")),
    ("github token", re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}")),
    ("aws access key", re.compile(r"AKIA[0-9A-Z]{16}")),
    ("bearer token", re.compile(r"Bearer\s+[A-Za-z0-9._\-]{20,}")),
    ("private key", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
    ("hardcoded password", re.compile(r"(?i)\bpassword\s*[:=]\s*\S{8,}")),
)


class ValidationError(ValueError):
    """Raised when a dataset fails validation."""


def find_secrets(text: str) -> list[str]:
    """Return names of secret patterns present in `text`."""
    return [name for name, pattern in SECRET_PATTERNS if pattern.search(text)]


def validate_records(records: Iterable[dict[str, object]]) -> dict[str, object]:
    """Validate a single split, returning counts; raises ValidationError on failure."""
    rows = list(records)
    if not rows:
        raise ValidationError("Split is empty")

    errors: list[str] = []
    ids: set[str] = set()
    seen = 0

    for i, row in enumerate(rows):
        missing = [col for col in COLUMNS if col not in row]
        if missing:
            errors.append(f"row {i}: missing columns {missing}")
            continue
        seen += 1

        for col in COLUMNS:
            if row[col] is None or (isinstance(row[col], str) and not row[col].strip()):
                errors.append(f"row {i}: empty or null {col}")

        snippet = str(row["log_snippet"])
        if len(snippet) < 20:
            errors.append(f"row {i}: log_snippet too short")
        secrets = find_secrets(snippet)
        if secrets:
            errors.append(f"row {i}: suspected secret in log_snippet ({', '.join(secrets)})")

        identifier = str(row["id"])
        if identifier in ids:
            errors.append(f"row {i}: duplicate id {identifier}")
        ids.add(identifier)

        severity, root_cause = str(row["severity"]), str(row["root_cause"])
        if severity not in SEVERITIES:
            errors.append(f"row {i}: invalid severity {severity!r}")
        if root_cause not in ROOT_CAUSES:
            errors.append(f"row {i}: invalid root_cause {root_cause!r}")
        try:
            split_label(str(row["triage_label"]))
        except ValueError as exc:
            errors.append(f"row {i}: {exc}")
        if row["triage_label"] != f"{severity}::{root_cause}":
            errors.append(f"row {i}: triage_label does not match severity/root_cause")
        if row["runbook_id"] != RUNBOOKS.get(root_cause, {}).get("runbook_id"):
            errors.append(f"row {i}: runbook_id does not match root_cause")
        if row["source"] != "synthetic":
            errors.append(f"row {i}: source must be 'synthetic'")

        if len(errors) >= 20:
            break

    if errors:
        raise ValidationError("Validation failed:\n  - " + "\n  - ".join(errors))

    return {
        "rows": seen,
        "unique_ids": len(ids),
        "severity_counts": dict(Counter(str(r["severity"]) for r in rows)),
        "root_cause_counts": dict(Counter(str(r["root_cause"]) for r in rows)),
    }


def validate_data_dir(data_dir: Path) -> dict[str, object]:
    """Validate all Parquet splits in `data_dir` and check split ID disjointness."""
    split_names = ("train", "validation", "test")
    all_ids: set[str] = set()
    summary: dict[str, object] = {}
    for name in split_names:
        path = data_dir / f"{name}.parquet"
        if not path.is_file():
            raise ValidationError(f"Missing split file: {path}")
        frame = pd.read_parquet(path)
        summary[name] = validate_records(frame.to_dict("records"))
        split_ids = set(frame["id"].astype(str))
        overlap = split_ids & all_ids
        if overlap:
            raise ValidationError(f"Split {name} shares {len(overlap)} ids with earlier splits")
        all_ids.update(split_ids)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate generated incident dataset")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    args = parser.parse_args(argv)
    summary = validate_data_dir(args.data_dir)
    for name, stats in summary.items():
        print(f"{name}: {stats['rows']} rows, {stats['unique_ids']} unique ids OK")
    print("Validation passed (schema, labels, runbooks, synthetic provenance, no secrets).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
