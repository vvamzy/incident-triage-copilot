"""Train the Incident Triage classifier (transformer or fast sklearn backend)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from . import __version__
from .inference import SKLEARN_FILE, TRANSFORMER_SUBDIR, save_config
from .taxonomy import ID2LABEL, LABEL2ID, TRIAGE_LABELS
from .validate import validate_data_dir

DEFAULT_TRANSFORMER = "answerdotai/ModernBERT-base"


def load_data(data_dir: Path) -> dict[str, pd.DataFrame]:
    """Validate and load train/validation/test Parquet splits."""
    validate_data_dir(data_dir)
    return {
        name: pd.read_parquet(data_dir / f"{name}.parquet")
        for name in ("train", "validation", "test")
    }


def train_sklearn(
    train_df: pd.DataFrame,
    output_dir: Path,
    seed: int = 42,
) -> dict[str, Any]:
    """Train a compact TF-IDF + LogisticRegression baseline (CPU, ~1 MB)."""
    import joblib

    pipeline = Pipeline(
        [
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    sublinear_tf=True,
                    min_df=2,
                    max_features=40_000,
                    strip_accents="unicode",
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    C=5.0,
                    max_iter=1000,
                    class_weight="balanced",
                    random_state=seed,
                ),
            ),
        ]
    )
    pipeline.fit(train_df["log_snippet"].astype(str), train_df["triage_label"].astype(str))
    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, output_dir / SKLEARN_FILE, compress=3)
    return {
        "backend": "sklearn",
        "base_model": "TF-IDF(1,2) + LogisticRegression(C=5.0, balanced)",
        "version": __version__,
        "seed": seed,
        "labels": list(TRIAGE_LABELS),
    }


def train_transformer(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    output_dir: Path,
    model_name: str = DEFAULT_TRANSFORMER,
    epochs: float = 2.0,
    batch_size: int = 16,
    learning_rate: float = 3e-5,
    max_length: int = 256,
    max_train_samples: int | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Fine-tune a sequence classification transformer with PyTorch/Transformers."""
    try:
        import torch
        from torch.utils.data import Dataset
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            Trainer,
            TrainingArguments,
            default_data_collator,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Transformer backend requires extra dependencies: pip install -e '.[transformer]'"
        ) from exc

    class LogDataset(Dataset):  # type: ignore[misc,valid-type]
        def __init__(self, frame: pd.DataFrame) -> None:
            self.texts = frame["log_snippet"].astype(str).tolist()
            self.labels = [LABEL2ID[str(x)] for x in frame["triage_label"]]

        def __len__(self) -> int:
            return len(self.texts)

        def __getitem__(self, idx: int) -> dict[str, Any]:
            encoded = tokenizer(
                self.texts[idx],
                truncation=True,
                max_length=max_length,
                padding="max_length",
            )
            encoded["labels"] = self.labels[idx]
            return encoded

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(TRIAGE_LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    train_frame = train_df if max_train_samples is None else train_df.head(max_train_samples)
    train_ds = LogDataset(train_frame)
    val_ds = LogDataset(val_df)

    use_cpu = not torch.cuda.is_available()
    args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="no",
        report_to="none",
        seed=seed,
        use_cpu=use_cpu,
        logging_steps=50,
    )
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=default_data_collator,
    )
    trainer.train()

    model_dir = output_dir / TRANSFORMER_SUBDIR
    model_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(model_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(model_dir))
    return {
        "backend": "transformer",
        "base_model": model_name,
        "version": __version__,
        "seed": seed,
        "max_length": max_length,
        "labels": list(TRIAGE_LABELS),
        "id2label": ID2LABEL,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the Incident Triage classifier")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("dist/model"))
    parser.add_argument("--backend", choices=("transformer", "sklearn"), default="transformer")
    parser.add_argument("--model-name", default=DEFAULT_TRANSFORMER)
    parser.add_argument("--epochs", type=float, default=2.0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    splits = load_data(args.data_dir)
    if args.backend == "sklearn":
        config = train_sklearn(splits["train"], args.output_dir, seed=args.seed)
    else:
        config = train_transformer(
            splits["train"],
            splits["validation"],
            args.output_dir,
            model_name=args.model_name,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.lr,
            max_length=args.max_length,
            max_train_samples=args.max_train_samples,
            seed=args.seed,
        )
    save_config(args.output_dir, config)
    print(f"Trained {config['backend']} model -> {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
