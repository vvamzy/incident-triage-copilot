# 🚨 Incident Triage Copilot

An end-to-end, DevOps-focused AI project published to the Hugging Face Hub:

| Artifact | Hub repo | Purpose |
| --- | --- | --- |
| Dataset | [`datasets/vamsimiriyala/incident-triage-logs`](https://huggingface.co/datasets/vamsimiriyala/incident-triage-logs) | 10,000 synthetic, labelled Kubernetes / CI-CD / IaC / network incident logs |
| Model | [`vamsimiriyala/incident-triage-classifier`](https://huggingface.co/vamsimiriyala/incident-triage-classifier) | `severity::root_cause` classifier (ModernBERT fine-tune or TF-IDF baseline) + eval metrics |
| Space | [`spaces/vamsimiriyala/incident-triage-copilot`](https://huggingface.co/spaces/vamsimiriyala/incident-triage-copilot) | Free Static Space: in-browser triage UI returning severity, confidence and remediation runbook |

GitHub source: `vvamzy/incident-triage-copilot` · HF username: `vamsimiriyala`

Everything is generated and published by GitHub Actions using **keyless OIDC Trusted
Publishers** — no long-lived `HF_TOKEN` secret is stored in GitHub.

## Architecture

```
src/generate_data.py ──> data/*.parquet ──> src/validate.py
                                              │
                     ┌────────────────────────┼───────────────────────┐
                     ▼                        ▼                       ▼
             cards (dataset card)      src/train.py            src/evaluate.py
                     │                        │                       │
                     ▼                        └───────────┬───────────┘
              dist/dataset/                               ▼
                                                     dist/model/
        static/ + src/export_web_model.py ──┐
        space/ + src/{inference,taxonomy}.py ┴─> src/package_space.py ──> dist/space/
                                                         │
                                    .github/workflows/publish.yml (hf CLI + OIDC)
                                                         │
                                    Hugging Face Hub: dataset + model + Space
```

`src/taxonomy.py` is the single source of truth for severities, root causes, combined
labels and remediation runbooks across dataset, model and Space. `static/triage.js`
reimplements the TF-IDF + LogisticRegression scoring in JavaScript (parity-tested
against Python in `tests/test_pipeline.py`), so the Space runs on the free Static tier
with no server. The Gradio app in `space/` is kept for an optional HF PRO upgrade.

## Local quickstart

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

# Fast sklearn backend (no GPU / PyTorch needed)
python -m src.generate_data --output-dir data --num-samples 10000 --seed 42
python -m src.validate --data-dir data
python -m src.cards --stats data/split_stats.json --output dist/dataset/README.md --hf-user vamsimiriyala
python -m src.train --backend sklearn --data-dir data --output-dir dist/model
python -m src.evaluate --data-dir data --model-dir dist/model --hf-user vamsimiriyala
python -m src.package_space --sdk static --backend sklearn --hf-user vamsimiriyala

# Inspect inference
python -c "from src.inference import TriagePredictor; \
p = TriagePredictor('dist/model'); \
print(p.predict('kubelet: pod api-1 was OOMKilled with exit code 137'))"
```

For the transformer backend (fine-tunes `answerdotai/ModernBERT-base`):

```bash
pip install -e ".[transformer]"
python -m src.train --backend transformer --data-dir data --output-dir dist/model \
  --epochs 2 --batch-size 16 --max-length 256
python -m src.evaluate --data-dir data --model-dir dist/model --min-macro-f1 0.85
```

Run checks:

```bash
ruff check . && ruff format --check . && pytest -q
```

## Publishing to Hugging Face via GitHub Actions

1. **Create the three public repositories under `vamsimiriyala` on Hugging Face**:
   - Model: [`vamsimiriyala/incident-triage-classifier`](https://huggingface.co/new)
   - Dataset: [`vamsimiriyala/incident-triage-logs`](https://huggingface.co/new/dataset)
   - Space: [`vamsimiriyala/incident-triage-copilot`](https://huggingface.co/new-space) (**Static SDK** — free; Gradio requires HF PRO)
2. **Configure Trusted Publishers** on each Hub repo's **Settings → Trusted Publishers**:
   - Provider: `GitHub Actions`
   - Claims (all exact): `repository` = `vvamzy/incident-triage-copilot`,
     `ref` = `refs/heads/main`,
     `workflow_ref` = `vvamzy/incident-triage-copilot/.github/workflows/publish.yml@refs/heads/main`
     (these pin the publisher to this workflow file on `main`)
3. **Set repository variables (optional)** under GitHub **Settings → Secrets and variables → Actions → Variables**:
   - `HF_USERNAME` is already defaulted to `vamsimiriyala` in both workflows — no need to set it
   - `MODEL_BACKEND` = `sklearn` (default; tiny, fast, Static Space) or `transformer` (ModernBERT fine-tune + Gradio Space, requires HF PRO)
4. **Push to `main`** (or trigger `workflow_dispatch`) — `publish.yml` generates the data,
   trains, enforces the `MIN_MACRO_F1` gate (0.85), renders both cards, exports the
   browser-ready model weights, packages the Static Space and uploads all three repos
   with `hf upload` using per-step `HF_OIDC_RESOURCE` scoping.

Version tags (`v*`) also trigger publishing, so you can cut a release when the model improves.

### Alternative: fine-grained token

If you prefer a token instead of OIDC, create a fine-grained Hugging Face write token,
save it as GitHub secret `HF_TOKEN`, and replace `HF_OIDC_RESOURCE` with
`HF_TOKEN: ${{ secrets.HF_TOKEN }}` in the three upload steps.

## Safety & limitations

- All training data is **synthetically generated** from templates in `src/generate_data.py`.
  `src/validate.py` rejects secret-like patterns before anything is published.
- Do not paste real credentials, customer logs or proprietary data into the demo Space.
- The model is a portfolio/demo artifact, not an autonomous production remediation system.

## License

MIT — see [LICENSE](LICENSE).
