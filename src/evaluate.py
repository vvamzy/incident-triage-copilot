"""Evaluate a trained triage model, enforce a quality gate and render its model card."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from .cards import render_model_card
from .inference import CONFIG_FILE, TriagePredictor
from .taxonomy import TRIAGE_LABELS, split_label


def evaluate(model_dir: Path, test_df: pd.DataFrame) -> dict[str, Any]:
    """Compute accuracy and macro-F1 for combined label, severity and root cause."""
    predictor = TriagePredictor(model_dir)
    texts = test_df["log_snippet"].astype(str).tolist()
    results = predictor.predict_batch(texts)

    y_true = test_df["triage_label"].astype(str).tolist()
    y_pred = [r.label for r in results]
    severity_true = test_df["severity"].astype(str).tolist()
    severity_pred = [r.severity for r in results]
    cause_true = test_df["root_cause"].astype(str).tolist()
    cause_pred = [r.root_cause for r in results]

    # Sanity-check that predictions always parse into the declared taxonomy.
    for label in y_pred:
        split_label(label)

    return {
        "backend": predictor.backend,
        "n_test": len(texts),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "severity_macro_f1": float(
            f1_score(severity_true, severity_pred, average="macro", zero_division=0)
        ),
        "root_cause_macro_f1": float(
            f1_score(cause_true, cause_pred, average="macro", zero_division=0)
        ),
        "classification_report": classification_report(
            y_true, y_pred, labels=list(TRIAGE_LABELS), zero_division=0, output_dict=True
        ),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=list(TRIAGE_LABELS)).tolist(),
        "labels": list(TRIAGE_LABELS),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate triage model and render its card")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--model-dir", type=Path, default=Path("dist/model"))
    parser.add_argument("--min-macro-f1", type=float, default=0.85)
    parser.add_argument("--hf-user", default=os.environ.get("HF_USERNAME", "your-username"))
    parser.add_argument("--metrics-out", type=Path, default=None)
    args = parser.parse_args(argv)

    test_df = pd.read_parquet(args.data_dir / "test.parquet")
    metrics = evaluate(args.model_dir, test_df)
    config = json.loads((args.model_dir / CONFIG_FILE).read_text(encoding="utf-8"))

    (args.model_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if args.metrics_out is not None:
        args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (args.model_dir / "README.md").write_text(
        render_model_card(metrics, config, args.hf_user), encoding="utf-8"
    )

    print(
        f"accuracy={metrics['accuracy']:.4f} macro_f1={metrics['macro_f1']:.4f} "
        f"severity_f1={metrics['severity_macro_f1']:.4f} "
        f"root_cause_f1={metrics['root_cause_macro_f1']:.4f}"
    )
    if metrics["macro_f1"] < args.min_macro_f1:
        print(f"FAILED quality gate: macro_f1 {metrics['macro_f1']:.4f} < {args.min_macro_f1:.4f}")
        return 1
    print(
        f"Quality gate passed (>= {args.min_macro_f1:.4f}); card -> {args.model_dir / 'README.md'}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
