import json
from unittest.mock import Mock

import pytest
import requests

from pipefail.contracts.schemas import (
    DiagnosisResult,
    FailureType,
    RepairAction,
)

from pipefail.workflows.ollama_workflow import (
    run_ollama_workflow,
)


def make_answer(
    failure_type="F5",
    action="MANUAL_REVIEW",
    column=None,
):
    return {
        "failure_type": failure_type,
        "recommended_action": action,
        "affected_column": column,
        "reason": "Evidence-based diagnosis",
        "evidence": ["Observed quality signal"],
        "uncertainty": "Low",
    }


def make_recommender(failure_type=FailureType.F5):
    recommender = Mock()

    diagnosis = DiagnosisResult(
        incident_id="test-incident",
        model_name="LIGHTGBM",
        failure_type=failure_type,
        recommended_action=RepairAction.MANUAL_REVIEW,
        confidence=0.99,
    )

    recommender.recommend.return_value = (
        diagnosis,
        None,
    )

    return recommender


def make_agent(answer=None):
    agent = Mock()

    agent.model = "qwen2.5:7b"
    agent.last_attempts = 1
    agent.last_latency_seconds = 1.0
    agent.last_errors = []
    agent.last_inference_metrics = {
        "tokens_per_second": 25.0
    }

    agent.diagnose.return_value = (
        make_answer() if answer is None else answer
    )

    return agent


def run_workflow(tmp_path, recommender, agent, **kwargs):
    arguments = {
        "recommender": recommender,
        "ollama": agent,
        "incident_id": "test-incident",
        "features": {},
        "output_dir": tmp_path,
    }

    arguments.update(kwargs)

    return run_ollama_workflow(**arguments)


def test_successful_workflow(tmp_path):
    audit = run_workflow(
        tmp_path,
        make_recommender(),
        make_agent(),
    )

    assert audit["architecture"] == "LIGHTGBM_OLLAMA"
    assert audit["diagnosis"]["failure_type"] == "F5"
    assert audit["lightgbm"]["label"] == "F5"
    assert audit["review_status"] == "PENDING_HUMAN_REVIEW"
    assert audit["live_data_modified"] is False
    assert audit["sandbox"] is None
    assert audit["error"] is None

    path = tmp_path / "test-incident_audit.json"

    assert path.exists()
    assert json.loads(path.read_text()) == json.loads(json.dumps(audit))


def test_clean_incident(tmp_path):
    audit = run_workflow(
        tmp_path,
        make_recommender(FailureType.NONE),
        make_agent(make_answer("NONE")),
    )

    assert audit["lightgbm"]["label"] == "CLEAN"
    assert audit["diagnosis"]["failure_type"] == "NONE"
    assert audit["review_status"] == "NO_ACTION"
    assert audit["live_data_modified"] is False


def test_ollama_failure_blocks_repair(tmp_path):
    agent = make_agent()

    agent.diagnose.side_effect = requests.ConnectionError(
        "Ollama unavailable"
    )

    agent.last_attempts = 3

    audit = run_workflow(
        tmp_path,
        make_recommender(),
        agent,
    )

    assert audit["diagnosis"]["failure_type"] == "UNKNOWN"
    assert audit["proposal"]["action"] == "MANUAL_REVIEW"
    assert audit["review_status"] == "BLOCKED_OLLAMA_ERROR"
    assert audit["sandbox"] is None
    assert audit["live_data_modified"] is False
    assert audit["api_metrics"]["diagnosis_response_success"] is False
    assert audit["error"] is not None


def test_llm_cannot_authorize_unsafe_action(tmp_path):
    agent = make_agent(
        make_answer(
            failure_type="F5",
            action="QUARANTINE_ROWS",
            column="trip_distance",
        )
    )

    audit = run_workflow(
        tmp_path,
        make_recommender(),
        agent,
    )

    assert audit["ollama"]["recommended_action"] == "QUARANTINE_ROWS"
    assert audit["proposal"]["action"] == "MANUAL_REVIEW"
    assert audit["proposal"]["human_approval_required"] is True
    assert audit["sandbox"] is None
    assert audit["live_data_modified"] is False


def test_f2_without_trusted_evidence(tmp_path):
    audit = run_workflow(
        tmp_path,
        make_recommender(FailureType.F2),
        make_agent(
            make_answer(
                "F2",
                "CONVERT_TYPE",
                "total_amount",
            )
        ),
    )

    assert audit["diagnosis"]["failure_type"] == "F2"
    assert audit["proposal"]["action"] == "MANUAL_REVIEW"
    assert audit["proposal"]["status"] != "SANDBOX_ELIGIBLE"
    assert audit["sandbox"] is None
    assert audit["live_data_modified"] is False


def test_llm_corrects_lightgbm(tmp_path):
    audit = run_workflow(
        tmp_path,
        make_recommender(FailureType.NONE),
        make_agent(
            make_answer("F6", "PAUSE_DOWNSTREAM")
        ),
    )

    assert audit["lightgbm"]["label"] == "CLEAN"
    assert audit["diagnosis"]["failure_type"] == "F6"
    assert audit["proposal"]["action"] == "PAUSE_DOWNSTREAM"
    assert audit["review_status"] == "PENDING_HUMAN_REVIEW"
    assert audit["live_data_modified"] is False


def test_clean_override_requires_review(tmp_path):
    audit = run_workflow(
        tmp_path,
        make_recommender(FailureType.F5),
        make_agent(make_answer("NONE")),
    )

    assert audit["diagnosis"]["failure_type"] == "NONE"
    assert audit["review_status"] == "PENDING_HUMAN_REVIEW"


def test_evidence_allowlist(tmp_path):
    agent = make_agent()

    run_workflow(
        tmp_path,
        make_recommender(),
        agent,
        raw_evidence={
            "logs": ["Quality check failed"],
            "credentials": "fake-secret",
            "raw_rows": ["sensitive data"],
            "source_code": "example code",
        },
    )

    payload = agent.diagnose.call_args.args[0]

    assert payload["evidence"] == {
        "logs": ["Quality check failed"]
    }


def test_oversized_evidence_rejected(tmp_path):
    agent = make_agent()

    with pytest.raises(ValueError, match="too large"):
        run_workflow(
            tmp_path,
            make_recommender(),
            agent,
            raw_evidence={
                "logs": ["x" * 13000]
            },
        )

    agent.diagnose.assert_not_called()


def test_invalid_incident_id(tmp_path):
    agent = make_agent()

    with pytest.raises(ValueError, match="Invalid incident ID"):
        run_workflow(
            tmp_path,
            make_recommender(),
            agent,
            incident_id="../unsafe-path",
        )

    agent.diagnose.assert_not_called()


def test_existing_audit_not_overwritten(tmp_path):
    path = tmp_path / "test-incident_audit.json"
    path.write_text("original audit")

    agent = make_agent()

    with pytest.raises(FileExistsError):
        run_workflow(
            tmp_path,
            make_recommender(),
            agent,
        )

    assert path.read_text() == "original audit"
    agent.diagnose.assert_not_called()


def test_nullability_requires_contract(tmp_path):
    with pytest.raises(ValueError, match="schema contract"):
        run_workflow(
            tmp_path,
            make_recommender(),
            make_agent(),
            trusted_nullability={
                "total_amount": False
            },
        )


def test_retry_recovery_audit(tmp_path):
    agent = make_agent()
    agent.last_attempts = 2
    agent.last_errors = [
        {
            "attempt": 1,
            "error_type": "Timeout",
            "status_code": None,
        }
    ]

    audit = run_workflow(
        tmp_path,
        make_recommender(),
        agent,
    )

    assert audit["api_metrics"]["attempts"] == 2
    assert audit["api_metrics"]["retry_recovered"] is True
    assert audit["api_metrics"]["diagnosis_response_success"] is True
    assert audit["inference_metrics"]["tokens_per_second"] == 25.0
