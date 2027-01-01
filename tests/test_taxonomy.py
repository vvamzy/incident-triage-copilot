from src.taxonomy import (
    ID2LABEL,
    LABEL2ID,
    ROOT_CAUSES,
    RUNBOOKS,
    SEVERITIES,
    TRIAGE_LABELS,
    make_label,
    runbook_for,
    split_label,
)


def test_taxonomy_is_consistent() -> None:
    assert len(TRIAGE_LABELS) == len(SEVERITIES) * len(ROOT_CAUSES)
    assert len(LABEL2ID) == len(ID2LABEL) == len(TRIAGE_LABELS)
    assert set(RUNBOOKS) == set(ROOT_CAUSES)
    for label in TRIAGE_LABELS:
        severity, cause = split_label(label)
        assert make_label(severity, cause) == label
        assert severity in SEVERITIES
        assert cause in ROOT_CAUSES
        assert runbook_for(cause)["runbook_id"]
        assert runbook_for(cause)["first_steps"]


def test_split_label_rejects_invalid() -> None:
    for bad in ("critical", "unknown::oom_kill", "critical::unknown", "critical/oom_kill"):
        try:
            split_label(bad)
        except ValueError:
            continue
        raise AssertionError(f"Expected ValueError for {bad!r}")
