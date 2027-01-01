"""Shared label taxonomy and remediation runbooks for Incident Triage Copilot.

Every artifact (dataset, model, Space) imports from this module so labels and runbooks
can never drift out of sync.
"""

from __future__ import annotations

SEVERITIES: tuple[str, ...] = ("critical", "warning", "info")

ROOT_CAUSES: tuple[str, ...] = (
    "oom_kill",
    "crash_loop",
    "image_pull",
    "disk_pressure",
    "node_unavailable",
    "ci_flaky_test",
    "iac_drift",
    "gateway_timeout",
    "tls_cert_expiry",
    "rbac_denied",
)

LABEL_SEPARATOR = "::"
TRIAGE_LABELS: tuple[str, ...] = tuple(
    f"{severity}{LABEL_SEPARATOR}{cause}" for severity in SEVERITIES for cause in ROOT_CAUSES
)

LABEL2ID: dict[str, int] = {label: idx for idx, label in enumerate(TRIAGE_LABELS)}
ID2LABEL: dict[int, str] = {idx: label for label, idx in LABEL2ID.items()}

RUNBOOKS: dict[str, dict[str, object]] = {
    "oom_kill": {
        "runbook_id": "RB-OOM-01",
        "title": "Kubernetes container OOMKilled",
        "first_steps": [
            "Check `kubectl describe pod <pod> -n <ns>` for Last State / OOMKilled and exit code 137.",
            "Compare `resources.requests.memory` and `resources.limits.memory` with actual RSS (`kubectl top pod`).",
            "Raise the memory limit or fix the memory leak; avoid setting limits equal to requests under bursts.",
        ],
        "command_hints": [
            "kubectl get events -n <ns> --sort-by=.lastTimestamp | grep -i oom",
            "kubectl describe pod <pod> -n <ns> | grep -A4 'Last State'",
        ],
        "doc_url": "https://kubernetes.io/docs/concepts/configuration/manage-resources-containers/",
    },
    "crash_loop": {
        "runbook_id": "RB-CRASH-02",
        "title": "CrashLoopBackOff application startup failure",
        "first_steps": [
            "Inspect current and previous container logs: `kubectl logs <pod> -n <ns> --previous`.",
            "Verify env vars, ConfigMaps, Secrets and entrypoint command/args.",
            "Check readiness/liveness probe thresholds for premature restarts.",
        ],
        "command_hints": [
            "kubectl logs <pod> -n <ns> --previous --tail=100",
            "kubectl get pod <pod> -n <ns> -o jsonpath='{.status.containerStatuses[0].restartCount}'",
        ],
        "doc_url": "https://kubernetes.io/docs/concepts/workloads/pods/pod-lifecycle/",
    },
    "image_pull": {
        "runbook_id": "RB-IMAGE-03",
        "title": "ImagePullBackOff / registry authentication",
        "first_steps": [
            "Confirm the image tag exists and is pullable from the cluster's registry mirror.",
            "Check `imagePullSecrets` in the pod spec and the registry credentials.",
            "Inspect node-level container runtime and network egress to the registry.",
        ],
        "command_hints": [
            "kubectl describe pod <pod> -n <ns> | grep -A8 'Events'",
            "kubectl get secret <pull-secret> -n <ns> -o jsonpath='{.data.\\.dockerconfigjson}' | base64 -d",
        ],
        "doc_url": "https://kubernetes.io/docs/tasks/configure-pod-container/pull-image-private-registry/",
    },
    "disk_pressure": {
        "runbook_id": "RB-DISK-04",
        "title": "Node DiskPressure / ephemeral storage exhaustion",
        "first_steps": [
            "Check node conditions and kubelet eviction thresholds.",
            "Find large container logs, emptyDir volumes or orphaned images on the node.",
            "Prune unused images and rotate logs; set `ephemeral-storage` requests/limits.",
        ],
        "command_hints": [
            "kubectl describe node <node> | grep -A6 'Conditions'",
            "kubectl get pods -A -o wide --field-selector spec.nodeName=<node>",
        ],
        "doc_url": "https://kubernetes.io/docs/concepts/scheduling-eviction/node-pressure-eviction/",
    },
    "node_unavailable": {
        "runbook_id": "RB-NODE-05",
        "title": "NodeNotReady / kubelet heartbeat lost",
        "first_steps": [
            "Check the node condition, kubelet status and last heartbeat timestamp.",
            "Verify cloud provider VM health, CNI connectivity and API server reachability.",
            "Cordon/drain the node for repair and confirm workloads reschedule cleanly.",
        ],
        "command_hints": [
            "kubectl get nodes -o wide",
            "kubectl describe node <node> | grep -A10 'Conditions'",
            "kubectl cordon <node> && kubectl drain <node> --ignore-daemonsets --delete-emptydir-data",
        ],
        "doc_url": "https://kubernetes.io/docs/concepts/architecture/nodes/",
    },
    "ci_flaky_test": {
        "runbook_id": "RB-CI-06",
        "title": "Flaky CI test / intermittent pipeline failure",
        "first_steps": [
            "Re-run the failing job in isolation to determine whether it is order- or timing-dependent.",
            "Inspect timestamps, retries and shared test fixtures for race conditions or external calls.",
            "Quarantine the test with an issue, stabilise waits/mocks, then re-enable with a flake tracker.",
        ],
        "command_hints": [
            "pytest tests/path/test_file.py -k <test_name> --count=10",
            "gh run rerun <run_id> --failed",
        ],
        "doc_url": "https://docs.github.com/en/actions/monitoring-and-troubleshooting-workflows",
    },
    "iac_drift": {
        "runbook_id": "RB-IAC-07",
        "title": "Terraform state drift / failed plan",
        "first_steps": [
            "Run a read-only `terraform plan` and capture the diff for review.",
            "Check for out-of-band manual changes in the cloud console and concurrent applies.",
            "Refresh state, reconcile the code with reality, and require PR approval before apply.",
        ],
        "command_hints": [
            "terraform plan -detailed-exitcode -out=tfplan",
            "terraform state list | grep <resource_address>",
        ],
        "doc_url": "https://developer.hashicorp.com/terraform/cli/commands/plan",
    },
    "gateway_timeout": {
        "runbook_id": "RB-NET-08",
        "title": "504 Gateway Timeout / upstream latency",
        "first_steps": [
            "Map the failing request path through ingress, gateway and upstream service metrics.",
            "Compare configured proxy/read timeouts with upstream p95/p99 latency.",
            "Check for thread-pool or connection exhaustion and add circuit breaking or timeouts.",
        ],
        "command_hints": [
            "kubectl logs <ingress-pod> -n ingress-nginx | grep '504'",
            "curl -sv --max-time 5 https://<host>/healthz",
        ],
        "doc_url": "https://kubernetes.io/docs/concepts/services-networking/ingress/",
    },
    "tls_cert_expiry": {
        "runbook_id": "RB-TLS-09",
        "title": "TLS certificate expired or hostname mismatch",
        "first_steps": [
            "Inspect the served certificate chain and remaining validity.",
            "Verify cert-manager issuance status / ACME challenge logs or load balancer certificate binding.",
            "Renew and reload the certificate, then confirm clients trust the full chain.",
        ],
        "command_hints": [
            "openssl s_client -connect <host>:443 -servername <host> </dev/null | openssl x509 -noout -dates",
            "kubectl get certificate -A",
        ],
        "doc_url": "https://cert-manager.io/docs/troubleshooting/",
    },
    "rbac_denied": {
        "runbook_id": "RB-RBAC-10",
        "title": "RBAC / IAM permission denied",
        "first_steps": [
            "Confirm the caller identity (ServiceAccount or IAM role) and the denied API action.",
            "Check Role/RoleBinding or ClusterRole/ClusterRoleBinding and cloud IAM policies.",
            "Apply least-privilege changes via GitOps rather than ad-hoc cluster-admin grants.",
        ],
        "command_hints": [
            "kubectl auth can-i <verb> <resource> -n <ns> --as=system:serviceaccount:<ns>:<sa>",
            "kubectl get rolebindings,clusterrolebindings -A | grep <sa>",
        ],
        "doc_url": "https://kubernetes.io/docs/reference/access-authn-authz/rbac/",
    },
}


def make_label(severity: str, root_cause: str) -> str:
    """Build the combined classification label."""
    return f"{severity}{LABEL_SEPARATOR}{root_cause}"


def split_label(label: str) -> tuple[str, str]:
    """Split a combined label into (severity, root_cause)."""
    severity, separator, root_cause = label.partition(LABEL_SEPARATOR)
    if not separator or severity not in SEVERITIES or root_cause not in ROOT_CAUSES:
        raise ValueError(f"Invalid triage label: {label!r}")
    return severity, root_cause


def runbook_for(root_cause: str) -> dict[str, object]:
    """Return the runbook for a root cause."""
    return RUNBOOKS[root_cause]
