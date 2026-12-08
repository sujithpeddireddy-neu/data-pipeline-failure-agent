"""Adapt generated repair-plan results to the dashboard audit format."""

import json

from pipefail.workflows.generated_plan_workflow import (
    run_generated_plan_workflow,
)


def run_generated_plan_demo(
    *,
    recommender,
    scenario,
    scenario_id,
    incident_id,
    output_dir,
    model,
):
    record = run_generated_plan_workflow(
        recommender=recommender,
        case=scenario,
        scenario_id=scenario_id,
        run_dir=output_dir,
        model=model,
        incident_id=incident_id,
    )

    plan = record.get("llm_generated_plan") or {}
    authorized = record.get("authorized_proposal")
    gate = record.get("gate_decision") or "FAIL_CLOSED"
    sandbox = record.get("sandbox")
    validation = record.get("validation")

    label = record.get("lightgbm_label") or "UNKNOWN"
    failure_type = "NONE" if label == "CLEAN" else label

    generated_action = plan.get("action", "MANUAL_REVIEW")

    proposal = authorized or {
        "incident_id": incident_id,
        "failure_type": failure_type,
        "action": "MANUAL_REVIEW",
        "status": "REVIEW_REQUIRED",
        "rationale": gate,
        "parameters": {},
        "human_approval_required": True,
    }

    if record.get("error"):
        review_status = "BLOCKED_PLAN_ERROR"

    elif gate.startswith("DENIED"):
        review_status = "BLOCKED_PLAN_REJECTED"

    elif gate.startswith("FAIL_CLOSED"):
        review_status = "BLOCKED_PLAN_ERROR"

    elif authorized is None:
        review_status = "PENDING_HUMAN_REVIEW"

    elif not sandbox:
        review_status = "BLOCKED_NOT_VALIDATED"

    elif sandbox.get("status") != "SUCCEEDED":
        review_status = "BLOCKED_SANDBOX_FAILED"

    elif not validation or (
        validation.get("status") != "PASSED"
        or validation.get("passed") is not True
    ):
        review_status = "BLOCKED_VALIDATION_FAILED"

    elif (
        record.get("candidate_unchanged") is not True
        or record.get("reference_unchanged") is not True
        or record.get("live_data_modified") is not False
    ):
        review_status = "BLOCKED_INTEGRITY_CHECK"

    else:
        review_status = "PENDING_HUMAN_REVIEW"

    audit = {
        "incident_id": incident_id,
        "architecture": "LIGHTGBM_QWEN_GENERATED_PLAN",
        "ollama_model": model,

        "lightgbm": {
            "label": label,
            "score_uncalibrated": record.get("lightgbm_score"),
        },

        "diagnosis": {
            "incident_id": incident_id,
            "model_name": "LightGBM",
            "failure_type": failure_type,
            "affected_column": plan.get("column"),
            "recommended_action": generated_action,
            "confidence": record.get("lightgbm_score"),
            "evidence": [plan["reason"]] if plan.get("reason") else [],
            "uncertainty": (
                "Generated repair plan requires independent "
                "authorization and human review."
            ),
        },

        "ollama": {
            "failure_type": None,
            "recommended_action": generated_action,
            "affected_column": plan.get("column"),
            "reason": plan.get("reason"),
            "evidence": plan.get("preconditions", []),
            "uncertainty": "Repair plan generation, not independent classification.",
        },

        "llm_generated_plan": record.get("llm_generated_plan"),
        "llm_attempts": record.get("llm_attempts", []),
        "llm_retry_count": record.get("llm_retry_count", 0),
        "gate_decision": gate,

        "proposal": proposal,
        "sandbox": sandbox,
        "validation": validation,
        "review_status": review_status,

        "candidate_unchanged": record.get("candidate_unchanged"),
        "reference_unchanged": record.get("reference_unchanged"),
        "live_data_modified": record.get("live_data_modified"),

        "error": record.get("error"),
        "generated_plan_record": record,
    }

    audit_path = output_dir / f"{incident_id}_audit.json"

    with audit_path.open("x", encoding="utf-8") as file:
        json.dump(audit, file, indent=2, default=str)

    return audit
