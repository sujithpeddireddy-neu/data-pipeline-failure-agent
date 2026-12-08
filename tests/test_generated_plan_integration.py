"""Integration tests for the experimental B3 dashboard workflow."""

import json

import pytest

from demo import backend
from pipefail.repair import generated_plan


@pytest.mark.parametrize(
    "scenario_id, expected_label, sandbox, validation, review",
    [
        (
            "f2_success",
            "F2",
            "SUCCEEDED",
            "PASSED",
            "PENDING_HUMAN_REVIEW",
        ),
        (
            "f2_unsafe",
            "F2",
            "FAILED",
            "NOT_EVALUATED",
            "BLOCKED_SANDBOX_FAILED",
        ),
        (
            "f3_null_spike",
            "F3",
            None,
            None,
            "PENDING_HUMAN_REVIEW",
        ),
    ],
)
def test_generated_plan_dashboard(
    monkeypatch,
    tmp_path,
    scenario_id,
    expected_label,
    sandbox,
    validation,
    review,
):
    monkeypatch.setattr(
        backend, "OUTPUT_ROOT", tmp_path
    )

    def fake_qwen(**kwargs):
        if kwargs["predicted_label"] == "F3":
            return {
                "action": "MANUAL_REVIEW",
                "column": "RatecodeID",
                "source_type": None,
                "target_type": None,
                "reason": "Null spike requires investigation.",
                "preconditions": [],
            }

        return {
            "action": "CONVERT_TYPE",
            "column": "total_amount",
            "source_type": "string",
            "target_type": "double",
            "reason": "Restore the reference schema.",
            "preconditions": [],
        }

    monkeypatch.setattr(
        generated_plan, "propose_with_qwen", fake_qwen
    )

    result = backend.run_demo("B3", scenario_id)

    summary = result["summary"]
    audit = result["audit"]

    assert summary["predicted_label"] == expected_label
    assert summary["sandbox_status"] == sandbox
    assert summary["validation_status"] == validation
    assert summary["review_status"] == review
    assert summary["live_data_modified"] is False
    assert summary["human_approval_required"] is True
    assert len(audit["llm_attempts"]) == 1

    if expected_label == "F2":
        assert summary["candidate_unchanged"] is True
        assert summary["reference_unchanged"] is True
        assert audit["gate_decision"].startswith("ELIGIBLE")
    else:
        assert audit["gate_decision"].startswith("SAFE_DEFERRAL")
        assert audit["sandbox"] is None

    record = audit["generated_plan_record"]

    with open(record["audit_path"]) as file:
        saved = json.load(file)

    assert saved["llm_attempts"] == audit["llm_attempts"]
    assert saved["live_data_modified"] is False
