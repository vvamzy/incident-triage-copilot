---
title: Incident Triage Copilot
emoji: 🚨
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.34.0
app_file: app.py
pinned: false
license: mit
tags:
  - devops
  - sre
  - log-analysis
  - kubernetes
  - incident-response
---

# 🚨 Incident Triage Copilot

Paste Kubernetes / CI-CD / Terraform / gateway logs to get a predicted **severity**,
**root cause**, confidence score and a step-by-step **remediation runbook**.

- Model: `{{HF_USERNAME}}/incident-triage-classifier`
- Dataset: `datasets/{{HF_USERNAME}}/incident-triage-logs` (100% synthetic)
- Source & CI/CD: GitHub → Hugging Face Hub with keyless OIDC Trusted Publishers

Built for demo and educational use. Do not paste credentials or customer logs.
