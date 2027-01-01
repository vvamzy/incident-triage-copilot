"""Unified inference for both sklearn and transformer model backends."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from huggingface_hub import hf_hub_download

try:
    from .taxonomy import ID2LABEL, LABEL2ID, TRIAGE_LABELS, runbook_for, split_label
except ImportError:  # when copied flat into a Hugging Face Space
    from taxonomy import ID2LABEL, LABEL2ID, TRIAGE_LABELS, runbook_for, split_label

CONFIG_FILE = "triage_config.json"
SKLEARN_FILE = "model.joblib"
TRANSFORMER_SUBDIR = "model"


@dataclass(frozen=True)
class TriageResult:
    """Structured triage prediction with its remediation runbook."""

    severity: str
    root_cause: str
    confidence: float
    label: str
    runbook: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "root_cause": self.root_cause,
            "confidence": round(self.confidence, 4),
            "label": self.label,
            "runbook_id": self.runbook["runbook_id"],
            "runbook_title": self.runbook["title"],
        }


def _resolve_file(path_or_repo: str | Path, filename: str, subdir: str = "") -> Path:
    """Resolve a local file or download it from a Hub model repo."""
    local = Path(path_or_repo)
    candidate = local / subdir / filename if subdir else local / filename
    if candidate.is_file():
        return candidate
    if local.exists():
        # A local directory that does not contain the expected file is a real error.
        raise FileNotFoundError(f"Expected model file not found: {candidate}")
    repo = str(path_or_repo)
    repo_file = f"{subdir}/{filename}" if subdir else filename
    return Path(hf_hub_download(repo_id=repo, filename=repo_file, repo_type="model"))


def _load_config(path_or_repo: str | Path) -> dict[str, Any]:
    config_path = _resolve_file(path_or_repo, CONFIG_FILE)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("backend") not in ("sklearn", "transformer"):
        raise ValueError(f"Unsupported triage backend: {config.get('backend')!r}")
    return config


class TriagePredictor:
    """Load a published or local triage model and predict severity, cause and runbook."""

    def __init__(self, path_or_repo: str | Path, config: dict[str, Any] | None = None) -> None:
        self.path_or_repo = str(path_or_repo)
        self.config = config if config is not None else _load_config(path_or_repo)
        self.backend = self.config["backend"]
        self._sklearn_model: Any = None
        self._transformer_model: Any = None
        self._tokenizer: Any = None

        if self.backend == "sklearn":
            import joblib

            model_path = _resolve_file(path_or_repo, SKLEARN_FILE)
            self._sklearn_model = joblib.load(model_path)
        else:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            model_dir = _resolve_file(path_or_repo, "config.json", subdir=TRANSFORMER_SUBDIR).parent
            self._tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
            self._transformer_model = AutoModelForSequenceClassification.from_pretrained(
                str(model_dir)
            )
            self._transformer_model.eval()
            self._torch = torch

    @classmethod
    @lru_cache(maxsize=8)
    def from_repo(cls, path_or_repo: str | Path) -> TriagePredictor:
        """Load and cache a predictor from a local directory or Hugging Face model repo."""
        return cls(path_or_repo, _load_config(path_or_repo))

    def predict_proba(self, texts: Sequence[str]) -> list[tuple[str, float]]:
        """Return (triage_label, confidence) for each log snippet."""
        if not texts:
            return []
        if self.backend == "sklearn":
            probabilities = self._sklearn_model.predict_proba(list(texts))
            classes = [str(c) for c in self._sklearn_model.classes_]
            results: list[tuple[str, float]] = []
            for row in probabilities:
                idx = int(row.argmax())
                results.append((classes[idx], float(row[idx])))
            return results

        torch = self._torch
        encoded = self._tokenizer(
            list(texts),
            return_tensors="pt",
            truncation=True,
            max_length=int(self.config.get("max_length", 256)),
            padding=True,
        )
        with torch.no_grad():
            logits = self._transformer_model(**encoded).logits
        probs = torch.softmax(logits, dim=-1)
        id2label = {int(k): str(v) for k, v in (self.config.get("id2label") or ID2LABEL).items()}
        out: list[tuple[str, float]] = []
        for row in probs:
            idx = int(row.argmax().item())
            label = id2label.get(idx, TRIAGE_LABELS[idx] if idx < len(TRIAGE_LABELS) else "")
            out.append((label, float(row[idx].item())))
        return out

    def predict_batch(self, texts: Sequence[str]) -> list[TriageResult]:
        """Return full triage results (severity, root cause, confidence, runbook)."""
        results: list[TriageResult] = []
        for label, confidence in self.predict_proba(texts):
            severity, root_cause = split_label(label)
            results.append(
                TriageResult(
                    severity=severity,
                    root_cause=root_cause,
                    confidence=confidence,
                    label=label,
                    runbook=runbook_for(root_cause),
                )
            )
        return results

    def predict(self, text: str) -> TriageResult:
        """Triage a single log snippet."""
        return self.predict_batch([text])[0]


def save_config(output_dir: Path, config: dict[str, Any]) -> None:
    """Persist the model configuration next to the weights."""
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / CONFIG_FILE).write_text(json.dumps(config, indent=2), encoding="utf-8")


__all__ = [
    "CONFIG_FILE",
    "ID2LABEL",
    "LABEL2ID",
    "SKLEARN_FILE",
    "TRANSFORMER_SUBDIR",
    "TriagePredictor",
    "TriageResult",
    "save_config",
]
