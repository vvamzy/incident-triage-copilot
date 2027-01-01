"""End-to-end smoke test of the fast backend, cards, inference and Space packaging."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from src.cards import render_dataset_card, render_model_card
from src.evaluate import evaluate
from src.generate_data import generate_records, write_splits
from src.inference import TriagePredictor
from src.package_space import package_space
from src.train import train_sklearn
from src.validate import validate_data_dir

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def trained(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    root = tmp_path_factory.mktemp("pipeline")
    data_dir = root / "data"
    model_dir = root / "model"
    write_splits(generate_records(600, seed=42), data_dir)
    validate_data_dir(data_dir)
    import pandas as pd

    train_df = pd.read_parquet(data_dir / "train.parquet")
    config = train_sklearn(train_df, model_dir, seed=42)
    from src.inference import save_config

    save_config(model_dir, config)
    return {"data": data_dir, "model": model_dir, "root": root}


def test_training_and_evaluation_gate(trained: dict[str, Path]) -> None:
    import pandas as pd

    test_df = pd.read_parquet(trained["data"] / "test.parquet")
    metrics = evaluate(trained["model"], test_df)
    assert metrics["n_test"] == len(test_df)
    assert metrics["macro_f1"] > 0.85
    assert metrics["severity_macro_f1"] > 0.85
    assert metrics["root_cause_macro_f1"] > 0.85
    assert len(metrics["confusion_matrix"]) == 30


def test_inference_returns_runbook(trained: dict[str, Path]) -> None:
    predictor = TriagePredictor(trained["model"])
    result = predictor.predict(
        "kubelet: pod api-5-x7k2m container payments-api was OOMKilled with exit code 137; "
        "memory limit 512Mi exceeded (rss=498Mi)"
    )
    assert result.severity in ("critical", "warning", "info")
    assert result.root_cause == "oom_kill"
    assert result.runbook["runbook_id"] == "RB-OOM-01"
    assert 0.0 <= result.confidence <= 1.0
    assert result.as_dict()["root_cause"] == "oom_kill"
    assert predictor.predict_batch([]) == []


def test_cards_have_valid_frontmatter_and_no_secrets(trained: dict[str, Path]) -> None:
    stats = json.loads((trained["data"] / "split_stats.json").read_text(encoding="utf-8"))
    config = json.loads((trained["model"] / "triage_config.json").read_text(encoding="utf-8"))
    metrics = (
        json.loads((trained["model"] / "metrics.json").read_text(encoding="utf-8"))
        if (trained["model"] / "metrics.json").exists()
        else evaluate(
            trained["model"], __import__("pandas").read_parquet(trained["data"] / "test.parquet")
        )
    )

    for card in (
        render_dataset_card(stats, "demo-user"),
        render_model_card(metrics, config, "demo-user"),
    ):
        assert card.startswith("---\n")
        _, frontmatter, body = card.split("---", 2)
        parsed = json.loads(frontmatter)
        assert parsed["license"] == "mit"
        assert "demo-user" in body
        assert "synthetic" in body.lower()
        if "model-index" in parsed:
            assert (
                parsed["model-index"][0]["results"][0]["dataset"]["type"]
                == "demo-user/incident-triage-logs"
            )


def test_package_static_space(trained: dict[str, Path]) -> None:
    out = trained["root"] / "static-space"
    files = package_space(
        static_dir=ROOT / "static",
        gradio_dir=ROOT / "space",
        src_dir=ROOT / "src",
        output_dir=out,
        hf_user="vamsimiriyala",
        sdk="static",
        backend="sklearn",
        model_dir=trained["model"],
    )
    assert {
        "index.html",
        "app.js",
        "triage.js",
        "styles.css",
        "README.md",
        "triage_web.json",
    } <= set(files)
    assert (out / "triage_web.json").stat().st_size > 0
    assert "{{HF_USERNAME}}" not in (out / "README.md").read_text(encoding="utf-8")
    assert "sdk: static" in (out / "README.md").read_text(encoding="utf-8")


def test_package_gradio_space(trained: dict[str, Path]) -> None:
    out = trained["root"] / "gradio-space"
    files = package_space(
        static_dir=ROOT / "static",
        gradio_dir=ROOT / "space",
        src_dir=ROOT / "src",
        output_dir=out,
        hf_user="demo-user",
        sdk="gradio",
        backend="transformer",
    )
    assert {"app.py", "requirements.txt", "README.md", "inference.py", "taxonomy.py"} <= set(files)
    assert 'HF_USERNAME = "demo-user"' in (out / "app.py").read_text(encoding="utf-8")
    assert "torch" in (out / "requirements.txt").read_text(encoding="utf-8")


def test_space_app_triage(trained: dict[str, Path], monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRIAGE_MODEL_REPO", str(trained["model"]))
    package_space(
        static_dir=ROOT / "static",
        gradio_dir=ROOT / "space",
        src_dir=ROOT / "src",
        output_dir=trained["root"] / "app-space",
        hf_user="demo-user",
        sdk="gradio",
        backend="sklearn",
    )
    spec = importlib.util.spec_from_file_location(
        "space_app", trained["root"] / "app-space" / "app.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    report, details = module.triage(
        "ERROR: TLS handshake failed for auth-gateway.prod.svc: certificate has expired"
    )
    assert details["root_cause"] == "tls_cert_expiry"
    assert "RB-TLS-09" in report
    assert "First response steps" in report

    demo = module.build_app()
    assert demo is not None


def test_static_js_matches_python_predictions(trained: dict[str, Path]) -> None:
    import shutil
    import subprocess

    if shutil.which("node") is None:
        pytest.skip("Node.js not available")

    from src.export_web_model import export_web_model

    web_json = trained["root"] / "triage_web.json"
    info = export_web_model(trained["model"], web_json)
    assert info["classes"] == 30
    assert info["bytes"] > 0

    import pandas as pd

    texts = (
        pd.read_parquet(trained["data"] / "test.parquet")["log_snippet"].astype(str).tolist()[:20]
    )
    texts_file = trained["root"] / "texts.json"
    texts_file.write_text(json.dumps(texts), encoding="utf-8")

    js_code = (
        "import { readFileSync } from 'fs';"
        f"import {{ predict }} from '{(ROOT / 'static' / 'triage.js').as_uri()}';"
        f"const model = JSON.parse(readFileSync('{web_json.as_posix()}','utf8'));"
        f"const texts = JSON.parse(readFileSync('{texts_file.as_posix()}','utf8'));"
        "console.log(JSON.stringify(texts.map(t => predict(t, model).label)));"
    )
    output = subprocess.check_output(["node", "--input-type=module", "-e", js_code], text=True)
    js_labels = json.loads(output.strip())
    py_labels = [r.label for r in TriagePredictor(trained["model"]).predict_batch(texts)]
    assert js_labels == py_labels
