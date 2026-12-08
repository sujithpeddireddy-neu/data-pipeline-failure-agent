"""Shared execution workflow for generated repair plans."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import time

from pipefail.contracts.schemas import FailureType
from pipefail.repair.generated_plan import (
    _hash,
    generate_checked_plan,
)
from pipefail.repair.sandbox import execute_in_sandbox
from pipefail.repair.validator import validate_sandbox


def run_generated_plan_workflow(
    *,
    recommender,
    case: dict,
    scenario_id: str,
    run_dir: Path,
    model: str = "qwen2.5:7b",
    timeout: int = 120,
    incident_id: str | None = None,
) -> dict:
    """Generate, authorize and validate a plan for the supplied incident."""
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    source = case["candidate_path"]
    clean_reference = case["reference_path"]
    source_before = _hash(source)
    reference_before = _hash(clean_reference)
    incident_id = incident_id or ("llmplan-" + scenario_id.replace("_", "-"))
    record: dict = {
        "prototype": "experimental LLM-generated structured plan, NOT production deployment",
        "scenario": scenario_id,
        "source": case["metadata"]["source"],
        "model": model,
        "lightgbm_label": None,
        "lightgbm_score": None,
        "authorized_proposal": None,
        "llm_generated_plan": None,
        "llm_attempts": [],
        "llm_retry_count": 0,
        "gate_decision": None,
        "sandbox": None,
        "validation": None,
        "outcome": "BLOCKED",
        "human_approval_required": True,
        "live_data_modified": False,
        "candidate_unchanged": None,
        "reference_unchanged": None,
    }
    start = time.perf_counter()
    try:
        classifier = recommender
        diagnosis, _ = classifier.recommend(case["features"], incident_id)
        label = "CLEAN" if diagnosis.failure_type == FailureType.NONE else diagnosis.failure_type.value
        record["lightgbm_label"] = label
        record["lightgbm_score"] = diagnosis.confidence
        plan, proposal, gate, attempts = generate_checked_plan(
            model=model, predicted_label=label,
            features=case["features"], evidence=case["raw_evidence"],
            incident_id=incident_id, timeout=timeout,
        )
        record["llm_generated_plan"] = plan
        record["llm_attempts"] = attempts
        record["llm_retry_count"] = max(0, len(attempts) - 1)
        record["gate_decision"] = gate

        if proposal is not None:
            record["authorized_proposal"] = asdict(proposal)
            record["authorized_proposal"]["action"] = proposal.action.value
            record["authorized_proposal"]["failure_type"] = proposal.failure_type.value
        if gate.startswith("FAIL_CLOSED"):
            record["error"] = (
                attempts[-1].get("error", gate)
                if attempts else gate
            )

        if proposal is None:
            record["outcome"] = (
                "MANUAL_REVIEW" if gate.startswith("SAFE_DEFERRAL")
                else "MANUAL_REVIEW_OR_BLOCKED"
            )
        elif source is None or clean_reference is None:
            record["outcome"] = "BLOCKED_NO_REFERENCE_OR_SOURCE"
        else:
            trial = execute_in_sandbox(proposal, source, run_dir / "sandbox")
            check = validate_sandbox(trial, clean_reference)
            record["sandbox"] = asdict(trial)
            record["validation"] = asdict(check)
            record["outcome"] = (
                "PENDING_HUMAN_REVIEW" if trial.status == "SUCCEEDED" and check.passed
                else "BLOCKED_UNSAFE_OR_UNVALIDATED"
            )
    except Exception as exc:
        record["error"] = f"{type(exc).__name__}: {exc}"
        record["gate_decision"] = "FAIL_CLOSED: plan generation or processing error"
    finally:
        record["elapsed_seconds"] = round(time.perf_counter() - start, 3)
        record["candidate_unchanged"] = (_hash(source) == source_before) if source else None
        record["reference_unchanged"] = (_hash(clean_reference) == reference_before) if clean_reference else None
        if record["outcome"] == "PENDING_HUMAN_REVIEW":
            if (
                record["candidate_unchanged"] is not True
                or record["reference_unchanged"] is not True
            ):
                record["outcome"] = "BLOCKED_INTEGRITY_CHECK"

        with (run_dir / "llm_plan_audit.json").open("x", encoding="utf-8") as f:
            json.dump(record, f, indent=2, default=str)
        record["audit_path"] = str(run_dir / "llm_plan_audit.json")
    return record
