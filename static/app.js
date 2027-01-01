/* Static Space UI for Incident Triage Copilot. */
import { predict } from "./triage.js";

const EXAMPLES = [
  "kubelet: pod payments-api-4821-x7k2m container payments-api was OOMKilled with exit code 137; memory limit 512Mi exceeded (rss=498Mi)",
  "WARN: CI job test-unit failed on first attempt and passed on retry; suspected flaky test in checkout-worker",
  "ERROR: TLS handshake failed for auth-gateway.prod.svc: certificate has expired; x509: certificate has expired",
  'ERROR: pods is forbidden: User "system:serviceaccount:prod:billing-cron" cannot list resource "pods" in namespace prod',
  "WARN: Terraform drift detected in workspace staging: 2 resources changed outside IaC for catalog-service",
];

let model = null;

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (ch) => ({
    "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
  })[ch]);
}

function render(result) {
  const rb = result.runbook;
  const steps = rb.first_steps.map((s) => `<li>${escapeHtml(s)}</li>`).join("");
  const commands = rb.command_hints.map((c) => `<pre><code>${escapeHtml(c)}</code></pre>`).join("");
  const details = {
    severity: result.severity,
    root_cause: result.rootCause,
    label: result.label,
    confidence: Number(result.confidence.toFixed(4)),
    runbook_id: rb.runbook_id,
  };
  document.getElementById("report").innerHTML = `
    <div class="badges">
      <span class="badge ${escapeHtml(result.severity)}">${escapeHtml(result.severity)}</span>
      <span class="badge neutral">${escapeHtml(result.rootCause)}</span>
      <span class="confidence">${(result.confidence * 100).toFixed(1)}% confidence</span>
    </div>
    <div class="bar"><div style="width:${(result.confidence * 100).toFixed(1)}%"></div></div>
    <p><strong>Runbook ${escapeHtml(rb.runbook_id)} — ${escapeHtml(rb.title)}</strong></p>
    <h3>First response steps</h3>
    <ol>${steps}</ol>
    <h3>Useful commands</h3>
    ${commands}
    <p><a href="${escapeHtml(rb.doc_url)}" target="_blank" rel="noopener">Reference documentation ↗</a></p>
    <details class="details"><summary>Structured output</summary><pre><code>${escapeHtml(JSON.stringify(details, null, 2))}</code></pre></details>
  `;
}

async function init() {
  const status = document.getElementById("status");
  const button = document.getElementById("triage-btn");
  const input = document.getElementById("log-input");
  const exampleList = document.getElementById("example-list");

  for (const example of EXAMPLES) {
    const btn = document.createElement("button");
    btn.type = "button";
    btn.textContent = example.length > 110 ? example.slice(0, 107) + "…" : example;
    btn.title = example;
    btn.addEventListener("click", () => { input.value = example; input.focus(); });
    exampleList.appendChild(btn);
  }

  button.addEventListener("click", () => {
    if (!model || !input.value.trim()) return;
    render(predict(input.value, model));
  });
  document.getElementById("clear-btn").addEventListener("click", () => {
    input.value = "";
    document.getElementById("report").innerHTML =
      '<p class="muted">Load an example or paste a log snippet, then click <strong>Triage incident</strong>.</p>';
  });
  input.addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key === "Enter") button.click();
  });

  try {
    const response = await fetch("./triage_web.json");
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    model = await response.json();
    status.textContent = "Model ready (in-browser)";
    status.className = "status ready";
    button.disabled = false;
  } catch (err) {
    status.textContent = "Model failed to load";
    status.className = "status error";
    document.getElementById("report").innerHTML =
      `<p class="muted">Could not load <code>triage_web.json</code>: ${escapeHtml(err.message)}</p>`;
  }
}

init();
