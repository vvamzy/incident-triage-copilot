---
title: Incident Triage Copilot
emoji: 🚨
colorFrom: blue
colorTo: indigo
sdk: static
license: mit
tags:
  - devops
  - sre
  - log-analysis
  - kubernetes
  - incident-response
---

# 🚨 Incident Triage Copilot

Paste Kubernetes / CI-CD / Terraform / gateway logs to predict **severity**, **root cause**,
confidence and the matching **remediation runbook** — entirely in your browser.

- Model: [`vamsimiriyala/incident-triage-classifier`](https://huggingface.co/vamsimiriyala/incident-triage-classifier)
- Dataset: [`datasets/vamsimiriyala/incident-triage-logs`](https://huggingface.co/datasets/vamsimiriyala/incident-triage-logs) (100% synthetic)
- Source & CI/CD: [`vvamzy/incident-triage-copilot`](https://github.com/vvamzy/incident-triage-copilot) — GitHub Actions → Hugging Face Hub with keyless OIDC Trusted Publishers

The TF-IDF + LogisticRegression weights are exported to `triage_web.json` and scored client-side,
so this Space runs on the free Static tier with zero server cost. Do not paste real credentials
or customer logs.
