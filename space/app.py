"""Gradio Space for Incident Triage Copilot.

Deployed to Hugging Face Spaces by `.github/workflows/publish.yml`.
`src/package_space.py` copies `inference.py` and `taxonomy.py` alongside this file.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import gradio as gr

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inference import TriagePredictor  # noqa: E402
from taxonomy import ROOT_CAUSES  # noqa: E402

HF_USERNAME = "{{HF_USERNAME}}"
MODEL_REPO = os.environ.get("TRIAGE_MODEL_REPO", f"{HF_USERNAME}/incident-triage-classifier")
DATASET_REPO = f"{HF_USERNAME}/incident-triage-logs"
SPACE_REPO = f"{HF_USERNAME}/incident-triage-copilot"

EXAMPLES = [
    "kubelet: pod payments-api-4821-x7k2m container payments-api was OOMKilled with exit code 137; memory limit 512Mi exceeded (rss=498Mi)",
    "WARN: CI job test-unit failed on first attempt and passed on retry; suspected flaky test in checkout-worker",
    "ERROR: TLS handshake failed for auth-gateway.prod.svc: certificate has expired; x509: certificate has expired",
    'ERROR: pods is forbidden: User "system:serviceaccount:prod:billing-cron" cannot list resource "pods" in namespace prod',
    "WARN: Terraform drift detected in workspace staging: 2 resources changed outside IaC for catalog-service",
]

_PREDICTOR: TriagePredictor | None = None


def get_predictor() -> TriagePredictor:
    global _PREDICTOR
    if _PREDICTOR is None:
        _PREDICTOR = TriagePredictor.from_repo(MODEL_REPO)
    return _PREDICTOR


def format_report(result: Any) -> str:
    """Render a human-readable triage report with runbook first steps."""
    runbook = result.runbook
    first_steps = "\n".join(f"{i}. {step}" for i, step in enumerate(runbook["first_steps"], 1))
    commands = "\n".join(f"- `{cmd}`" for cmd in runbook["command_hints"])
    confidence_pct = result.confidence * 100
    return (
        f"## Triage result: `{result.severity}` / `{result.root_cause}`\n\n"
        f"Confidence: **{confidence_pct:.1f}%** · Label: `{result.label}` · "
        f"Runbook: **{runbook['runbook_id']} — {runbook['title']}**\n\n"
        f"### First response steps\n{first_steps}\n\n"
        f"### Useful commands\n{commands}\n\n"
        f"Reference: [Kubernetes / tool docs]({runbook['doc_url']})\n"
    )


def triage(log_snippet: str) -> tuple[str, dict[str, Any]]:
    """Triage a log snippet; return (markdown report, structured JSON)."""
    if not log_snippet or not log_snippet.strip():
        raise gr.Error("Paste a log snippet or pick an example first.")
    result = get_predictor().predict(log_snippet)
    return format_report(result), result.as_dict()


def build_app() -> gr.Blocks:
    """Construct the Gradio UI."""
    with gr.Blocks(title="Incident Triage Copilot") as demo:
        gr.Markdown(
            "# 🚨 Incident Triage Copilot\n"
            "Paste Kubernetes, CI/CD, Terraform or gateway logs to predict **severity**, "
            "**root cause**, and the matching **remediation runbook**.\n\n"
            f"Model: [{MODEL_REPO}](https://huggingface.co/{MODEL_REPO}) · "
            f"Dataset: [{DATASET_REPO}](https://huggingface.co/datasets/{DATASET_REPO}) · "
            "100% synthetic training data — never paste real secrets or customer logs."
        )
        with gr.Row():
            with gr.Column(scale=3):
                log_input = gr.Textbox(
                    label="Log snippet",
                    placeholder="Paste an error, warning or incident excerpt here...",
                    lines=10,
                )
                triage_btn = gr.Button("Triage incident", variant="primary")
                with gr.Accordion("Root cause taxonomy", open=False):
                    gr.Markdown("\n".join(f"- `{cause}`" for cause in ROOT_CAUSES))
            with gr.Column(scale=4):
                report = gr.Markdown(label="Triage report")
                details = gr.JSON(label="Structured output")

        gr.Examples(examples=EXAMPLES, inputs=log_input, label="Try an example")
        triage_btn.click(fn=triage, inputs=log_input, outputs=[report, details])
    return demo


if __name__ == "__main__":
    build_app().launch()
