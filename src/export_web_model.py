"""Export the sklearn TF-IDF + LogisticRegression model for in-browser Static Space inference."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from . import __version__
from .inference import SKLEARN_FILE
from .taxonomy import RUNBOOKS


def export_web_model(model_dir: Path, output_path: Path) -> dict[str, Any]:
    """Serialize vectorizer + classifier weights to a compact browser-friendly JSON file."""
    import joblib

    pipeline = joblib.load(model_dir / SKLEARN_FILE)
    vectorizer = pipeline.named_steps["tfidf"]
    classifier = pipeline.named_steps["clf"]

    vocabulary: dict[str, int] = {
        str(term): int(idx) for term, idx in vectorizer.vocabulary_.items()
    }
    idf = [round(float(x), 6) for x in vectorizer.idf_]
    coefficients = [
        [round(float(v), 5) if abs(v) > 1e-5 else 0 for v in row] for row in classifier.coef_
    ]
    intercept = [round(float(v), 5) for v in classifier.intercept_]

    payload: dict[str, Any] = {
        "meta": {
            "version": __version__,
            "backend": "sklearn-web",
            "base_model": "TF-IDF(1,2) + LogisticRegression",
            "note": "Client-side inference for the free Hugging Face Static Space",
        },
        "vectorizer": {
            "vocab": vocabulary,
            "idf": idf,
            "token_pattern": str(vectorizer.token_pattern),
            "ngram_range": list(vectorizer.ngram_range),
            "sublinear_tf": bool(vectorizer.sublinear_tf),
            "norm": vectorizer.norm,
        },
        "classifier": {
            "labels": [str(label) for label in classifier.classes_],
            "coef": coefficients,
            "intercept": intercept,
        },
        "runbooks": RUNBOOKS,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    return {
        "terms": len(vocabulary),
        "classes": len(intercept),
        "bytes": output_path.stat().st_size,
    }


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Export triage model for the Static Space")
    parser.add_argument("--model-dir", type=Path, default=Path("dist/model"))
    parser.add_argument("--output", type=Path, default=Path("dist/space/triage_web.json"))
    args = parser.parse_args(argv)
    info = export_web_model(args.model_dir, args.output)
    print(f"Exported web model -> {args.output} ({info})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
