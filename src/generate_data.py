"""Deterministic synthetic generator for DevOps incident log snippets.

All data is fabricated: no real customer logs, hostnames, tokens or credentials.
Run `python -m src.generate_data --help` for options.
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from .taxonomy import ROOT_CAUSES, RUNBOOKS, SEVERITIES, make_label

SERVICES = (
    "payments-api",
    "checkout-worker",
    "auth-gateway",
    "orders-service",
    "search-indexer",
    "notification-dispatcher",
    "billing-cron",
    "ingress-nginx",
    "catalog-service",
    "reporting-etl",
)
NAMESPACES = ("prod", "staging", "platform", "observability")
NODES = ("ip-10-0-1-24", "ip-10-0-2-51", "ip-10-0-3-18", "ip-10-0-4-77")
REGISTRY = "registry.internal.example"

# Primary log templates keyed by root_cause -> severity -> templates.
# Each template carries lexical cues for both its root cause and its severity.
TEMPLATES: dict[str, dict[str, tuple[str, ...]]] = {
    "oom_kill": {
        "critical": (
            "kubelet: pod={pod} container={service} was OOMKilled with exit code 137; memory limit {mem_limit}Mi exceeded (rss={mem_used}Mi)",
            "FATAL: {service} crashed with OOMKilled signal SIGKILL in namespace {ns}; container memory usage hit {mem_used}Mi/{mem_limit}Mi",
            "kernel: Memory cgroup out of memory: Killed process {pid} ({service}) total-vm:{vm}kB anon-rss:{mem_used}kB; pod {pod} terminated OOMKilled",
        ),
        "warning": (
            "WARN: {service} memory pressure at {pct}% of {mem_limit}Mi limit in pod {pod}; GC pauses increasing",
            "kubelet: container {service} in {pod} approaching memory limit ({mem_used}Mi/{mem_limit}Mi), consider tuning requests",
        ),
        "info": (
            "INFO: pod {pod} restarted after previous OOMKilled event; memory limit now set to {mem_limit}Mi",
            "INFO: vertical pod autoscaler recorded OOMKilled recommendation for {service} in {ns}",
        ),
    },
    "crash_loop": {
        "critical": (
            "kubelet: pod {pod} in namespace {ns} is in CrashLoopBackOff; container {service} exited with code {exit_code}",
            "ERROR: {service} startup failed: unhandled exception during bootstrap in pod {pod}; back-off restarting failed container",
            "FATAL: {service} cannot start, missing required configuration key DATABASE_URL; pod {pod} restarting repeatedly",
        ),
        "warning": (
            "WARN: pod {pod} restarted {restarts} times in {minutes}m; {service} CrashLoopBackOff back-off delay increasing",
            "kubelet: Back-off restarting failed container {service} in pod {pod}; liveness probe failed: HTTP probe failed with statuscode 500",
        ),
        "info": (
            "INFO: pod {pod} recovered from CrashLoopBackOff after ConfigMap update for {service}",
            "INFO: {service} container started successfully on attempt {restarts} in namespace {ns}",
        ),
    },
    "image_pull": {
        "critical": (
            'kubelet: Failed to pull image "{registry}/{service}:{tag}": rpc error: code = Unknown desc = unauthorized: authentication required',
            "ERROR: ImagePullBackOff for pod {pod}; manifest unknown for {registry}/{service}:{tag}",
        ),
        "warning": (
            "WARN: ErrImagePull while pulling {registry}/{service}:{tag} on node {node}; retrying with backoff",
            "kubelet: Failed to pull image {registry}/{service}:{tag}: dial tcp lookup registry: i/o timeout; pod {pod} in ImagePullBackOff",
        ),
        "info": (
            "INFO: image {registry}/{service}:{tag} pulled successfully on node {node} after registry mirror failover",
        ),
    },
    "disk_pressure": {
        "critical": (
            "kubelet: DiskPressure on node {node}; available ephemeral storage {disk_free}Gi below eviction threshold, evicting pod {pod}",
            "ERROR: no space left on device in /var/lib/kubelet on node {node}; {service} cannot write to emptyDir volume",
        ),
        "warning": (
            "WARN: node {node} ephemeral storage usage at {disk_pct}% ({disk_free}Gi free); image garbage collection triggered",
            "kubelet: disk usage on node {node} reached eviction hard threshold soft; monitoring container logs for {service}",
        ),
        "info": (
            "INFO: node {node} DiskPressure condition cleared after image prune; {disk_free}Gi available",
        ),
    },
    "node_unavailable": {
        "critical": (
            "kubelet: NodeNotReady on node {node}; node controller marked node Unknown after heartbeat timeout",
            "ERROR: node {node} lost Ready status; {restarts} pods evicted, scheduler cannot place {service} replicas",
        ),
        "warning": (
            "WARN: kubelet on node {node} missed {missed_beats} consecutive status heartbeats; API server waiting for node update",
            "WARN: CNI plugin on node {node} reporting degraded health; pod network readiness checks slow for {service}",
        ),
        "info": (
            "INFO: node {node} returned to Ready condition; {service} pods rescheduled successfully",
        ),
    },
    "ci_flaky_test": {
        "critical": (
            "CI pipeline #{build}: ERROR job test-unit failed on main: 3 tests failed with AssertionError in {service}; blocking deployment",
            "ERROR: integration test suite failed in CI run {build}: expected 200 got 503 on /healthz (intermittent)",
        ),
        "warning": (
            "WARN: CI job test-unit on #{build} failed on first attempt and passed on retry; suspected flaky test in {service}",
            "WARN: flaky test detected in tests/test_{service}.py: timeout waiting for fixture after {duration_ms}ms; retry 1/3",
        ),
        "info": (
            "INFO: CI pipeline #{build} for {service} passed after automatic retry; flake report filed for tests/test_{service}.py",
        ),
    },
    "iac_drift": {
        "critical": (
            "terraform apply ERROR: resource aws_security_group.{service} was modified out-of-band; state lock conflict on workspace {ns}",
            "ERROR: terraform plan failed for stack {ns}: Provider produced inconsistent result after apply for kubernetes_deployment.{service}",
        ),
        "warning": (
            "WARN: Terraform drift detected in workspace {ns}: 2 resources changed outside IaC for {service}; review plan before apply",
            "WARN: terraform plan -detailed-exitcode returned exit code 2 (non-empty diff) for module {service} in {ns}",
        ),
        "info": (
            "INFO: terraform refresh completed for workspace {ns}; drift on module {service} reconciled via pull request #{build}",
        ),
    },
    "gateway_timeout": {
        "critical": (
            "ERROR: upstream timed out (110: Connection timed out) while reading response header from {service}; 504 Gateway Timeout in {ns}",
            "FATAL: ingress-nginx returned 504 for POST /api/v1/orders on {service}; upstream {pod} exceeded read timeout {duration_ms}ms",
        ),
        "warning": (
            "WARN: upstream response for {service} took {duration_ms}ms (p99 threshold {threshold_ms}ms); gateway retry scheduled",
            "WARN: 504 Gateway Timeout rate for {service} rose to {pct}% over 5m; connection pool saturation on {node}",
        ),
        "info": (
            "INFO: gateway timeout budget for {service} raised to {threshold_ms}ms; 504 rate back to baseline",
        ),
    },
    "tls_cert_expiry": {
        "critical": (
            "ERROR: TLS handshake failed for {service}.{ns}.svc: certificate has expired (NotAfter {cert_date}); x509: certificate has expired",
            "FATAL: cert-manager unable to renew certificate {service}-tls in {ns}; issuing CA returned 403; clients receive 526",
        ),
        "warning": (
            "WARN: certificate for {service}.{ns}.svc expires in {days} days; cert-manager renewal not yet complete",
            "WARN: TLS cert chain for {service} missing intermediate CA; some clients report handshake verification failure",
        ),
        "info": (
            "INFO: certificate {service}-tls in {ns} renewed successfully; new NotAfter {cert_date}",
        ),
    },
    "rbac_denied": {
        "critical": (
            'ERROR: pods is forbidden: User "system:serviceaccount:{ns}:{service}" cannot list resource "pods" in API group "" in namespace {ns}',
            "FATAL: {service} cannot read Secret db-credentials: forbidden (RBAC) for ServiceAccount {service} in {ns}",
        ),
        "warning": (
            "WARN: permission check denied for {service} on secrets in {ns}; operator retrying with reduced scope",
            "WARN: IAM AccessDenied for sts:AssumeRole by role {service}-{ns}; deployment pipeline degraded",
        ),
        "info": (
            "INFO: RoleBinding for {service} updated in {ns}; forbidden errors resolved after GitOps sync",
        ),
    },
}

# Severity sampling weights per root cause (critical/warning/info).
SEVERITY_WEIGHTS: dict[str, tuple[float, float, float]] = {
    "oom_kill": (0.55, 0.30, 0.15),
    "crash_loop": (0.55, 0.30, 0.15),
    "image_pull": (0.40, 0.40, 0.20),
    "disk_pressure": (0.45, 0.35, 0.20),
    "node_unavailable": (0.50, 0.35, 0.15),
    "ci_flaky_test": (0.35, 0.40, 0.25),
    "iac_drift": (0.35, 0.40, 0.25),
    "gateway_timeout": (0.45, 0.35, 0.20),
    "tls_cert_expiry": (0.45, 0.35, 0.20),
    "rbac_denied": (0.45, 0.35, 0.20),
}

CONTEXT_LINES = (
    "INFO: health check succeeded for {service} in {ns}",
    "INFO: metrics scrape completed for pod {pod} in {ns}",
    "INFO: config reload requested by operator {build}",
    "DEBUG: request_id={request_id} trace sampled",
    "INFO: autoscaler evaluated {service} replicas=3",
)

COLUMNS = (
    "id",
    "timestamp",
    "service",
    "namespace",
    "log_snippet",
    "severity",
    "root_cause",
    "triage_label",
    "runbook_id",
    "remediation",
    "source",
)


def _context(rng: random.Random, values: dict[str, object]) -> str:
    return rng.choice(CONTEXT_LINES).format(**values)


def generate_example(rng: random.Random, index: int, base_time: datetime) -> dict[str, object]:
    """Generate a single deterministic synthetic incident record."""
    root_cause = rng.choice(ROOT_CAUSES)
    severity = rng.choices(SEVERITIES, weights=SEVERITY_WEIGHTS[root_cause], k=1)[0]
    template = rng.choice(TEMPLATES[root_cause][severity])

    service = rng.choice(SERVICES)
    namespace = rng.choice(NAMESPACES)
    pod = f"{service}-{rng.randint(5, 99999)}-{rng.choice(('x7k2m', 'b9q4p', 'd2v8n', 'f6t3w'))}"
    values: dict[str, object] = {
        "pod": pod,
        "service": service,
        "ns": namespace,
        "node": rng.choice(NODES),
        "registry": REGISTRY,
        "tag": f"v{rng.randint(1, 9)}.{rng.randint(0, 20)}.{rng.randint(0, 9)}",
        "mem_limit": rng.choice((256, 512, 1024, 2048)),
        "mem_used": rng.choice((240, 498, 990, 1990)),
        "vm": rng.randint(400000, 3000000),
        "pid": rng.randint(1000, 32000),
        "pct": rng.randint(82, 99),
        "disk_pct": rng.randint(84, 99),
        "disk_free": rng.choice((0.2, 0.5, 1.1, 2.4)),
        "exit_code": rng.choice((1, 2, 137, 139)),
        "restarts": rng.randint(2, 17),
        "minutes": rng.randint(3, 30),
        "missed_beats": rng.randint(3, 12),
        "build": rng.randint(100, 9999),
        "duration_ms": rng.choice((1500, 3200, 5000, 12000, 30000)),
        "threshold_ms": rng.choice((1000, 2000, 5000, 10000)),
        "days": rng.randint(1, 14),
        "cert_date": (base_time + timedelta(days=rng.randint(-10, 30))).strftime("%Y-%m-%d"),
        "request_id": f"req-{rng.getrandbits(48):012x}",
    }

    lines = [template.format(**values)]
    extra = rng.choices((0, 1, 2), weights=(0.65, 0.25, 0.10), k=1)[0]
    if extra:
        noise = [_context(rng, values) for _ in range(extra)]
        if rng.random() < 0.5:
            lines = noise + lines
        else:
            lines = lines + noise

    timestamp = base_time + timedelta(seconds=index * rng.randint(1, 40))
    runbook = RUNBOOKS[root_cause]
    return {
        "id": f"inc-{index:06d}",
        "timestamp": timestamp.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "service": service,
        "namespace": namespace,
        "log_snippet": "\n".join(lines),
        "severity": severity,
        "root_cause": root_cause,
        "triage_label": make_label(severity, root_cause),
        "runbook_id": runbook["runbook_id"],
        "remediation": " ".join(runbook["first_steps"]),  # type: ignore[arg-type]
        "source": "synthetic",
    }


def generate_records(num_samples: int, seed: int = 42) -> list[dict[str, object]]:
    """Generate `num_samples` records and return them shuffled deterministically."""
    if num_samples < 1:
        raise ValueError("num_samples must be >= 1")
    rng = random.Random(seed)
    base_time = datetime(2026, 1, 1, tzinfo=timezone.utc)
    records = [generate_example(rng, i, base_time) for i in range(num_samples)]
    rng.shuffle(records)
    return records


def stratified_split(
    records: list[dict[str, object]],
    val_frac: float = 0.1,
    test_frac: float = 0.1,
    seed: int = 42,
) -> dict[str, list[dict[str, object]]]:
    """Split records into train/validation/test preserving triage_label distribution."""
    if not 0 < val_frac + test_frac < 1:
        raise ValueError("val_frac + test_frac must be between 0 and 1")
    rng = random.Random(seed)
    by_label: dict[str, list[dict[str, object]]] = defaultdict(list)
    for record in records:
        by_label[str(record["triage_label"])].append(record)

    splits: dict[str, list[dict[str, object]]] = {"train": [], "validation": [], "test": []}
    for label in sorted(by_label):
        group = by_label[label]
        rng.shuffle(group)
        n = len(group)
        n_val = max(1, int(round(n * val_frac))) if n >= 3 else 0
        n_test = max(1, int(round(n * test_frac))) if n >= 3 else 0
        if n_val + n_test >= n:
            n_val, n_test = max(0, (n - 1) // 2), max(0, n - 1 - (n - 1) // 2)
        splits["validation"].extend(group[:n_val])
        splits["test"].extend(group[n_val : n_val + n_test])
        splits["train"].extend(group[n_val + n_test :])

    for name in splits:
        rng.shuffle(splits[name])
    return splits


def write_splits(
    records: list[dict[str, object]], output_dir: Path, seed: int = 42
) -> dict[str, object]:
    """Write Parquet splits and split metadata; return summary stats."""
    output_dir.mkdir(parents=True, exist_ok=True)
    splits = stratified_split(records, seed=seed)
    for name, rows in splits.items():
        pd.DataFrame(rows, columns=list(COLUMNS)).to_parquet(
            output_dir / f"{name}.parquet", index=False, engine="pyarrow"
        )

    stats: dict[str, object] = {
        "num_samples": len(records),
        "seed": seed,
        "column_names": list(COLUMNS),
        "splits": {name: len(rows) for name, rows in splits.items()},
        "severity_distribution": dict(Counter(str(r["severity"]) for r in records)),
        "root_cause_distribution": dict(Counter(str(r["root_cause"]) for r in records)),
        "triage_label_distribution": dict(Counter(str(r["triage_label"]) for r in records)),
        "synthetic": True,
    }
    (output_dir / "split_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic DevOps incident logs")
    parser.add_argument("--output-dir", type=Path, default=Path("data"))
    parser.add_argument("--num-samples", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    records = generate_records(args.num_samples, args.seed)
    stats = write_splits(records, args.output_dir, seed=args.seed)
    print(f"Generated {stats['num_samples']} synthetic incidents -> {args.output_dir}")
    print(f"Splits: {stats['splits']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
