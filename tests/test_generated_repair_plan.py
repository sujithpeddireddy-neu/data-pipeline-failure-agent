"""Offline safety tests for the isolated experimental Qwen repair-plan gate."""
from pipefail.repair.generated_plan import authorize_plan


def evidence():
    return {
        "reference": {"exists": True, "row_count": 3, "schema": {"total_amount": "double"}},
        "candidate": {"exists": True, "row_count": 3, "schema": {"total_amount": "string"}},
        "schema_diff": {"type_changes": [{"column": "total_amount"}], "missing_columns": [], "added_columns": []},
    }


def plan(action="CONVERT_TYPE", column="total_amount", target="double", source="string"):
    return {"action": action, "column": column, "source_type": source,
            "target_type": target, "reason": "Observed isolated type mismatch",
            "preconditions": ["Matching reference schema is present"]}


def test_llm_generated_plan_accepted_only_for_exact_f2():
    proposed, msg = authorize_plan(plan=plan(), predicted_label="F2", evidence=evidence(), incident_id="case1")
    assert proposed is not None
    assert proposed.status == "SANDBOX_ELIGIBLE"
    assert proposed.parameters == {"column": "total_amount", "source_type": "string", "target_type": "double"}


def test_llm_cannot_change_target_type():
    proposed, msg = authorize_plan(plan=plan(target="float"), predicted_label="F2", evidence=evidence(), incident_id="case2")
    assert proposed is None and msg.startswith("DENIED")


def test_llm_cannot_change_column():
    proposed, msg = authorize_plan(plan=plan(column="other_column"), predicted_label="F2", evidence=evidence(), incident_id="case3")
    assert proposed is None and msg.startswith("DENIED")


def test_llm_cannot_quarantine_f3():
    proposed, msg = authorize_plan(plan=plan(action="QUARANTINE_ROWS"), predicted_label="F3", evidence=evidence(), incident_id="case4")
    assert proposed is None and msg.startswith("DENIED")


def test_llm_cannot_override_lightgbm_f5_to_f2():
    proposed, msg = authorize_plan(plan=plan(), predicted_label="F5", evidence=evidence(), incident_id="case5")
    assert proposed is None and msg.startswith("DENIED")


def test_refuse_missing_reference_evidence():
    incomplete = evidence()
    del incomplete["reference"]
    proposed, msg = authorize_plan(plan=plan(), predicted_label="F2", evidence=incomplete, incident_id="case6")
    assert proposed is None and msg.startswith("DENIED")


def test_f3_manual_review_is_a_safe_deferral():
    proposed, msg = authorize_plan(
        plan=plan(action="MANUAL_REVIEW", column="RatecodeID", source=None, target=None),
        predicted_label="F3", evidence={"column_statistics": {"RatecodeID": {"null_rate_increase_pp": 30}}},
        incident_id="f3",
    )
    assert proposed is None
    assert msg.startswith("SAFE_DEFERRAL")


def test_f3_wrong_cast_gets_one_corrective_retry(monkeypatch):
    from pipefail.repair import generated_plan as prototype

    calls = []
    def fake_qwen(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            return plan(column="RatecodeID", source="float", target="int")
        return plan(action="MANUAL_REVIEW", column="RatecodeID", source=None, target=None)

    monkeypatch.setattr(prototype, "propose_with_qwen", fake_qwen)
    final_plan, proposal, gate, attempts = prototype.generate_checked_plan(
        model="mock", predicted_label="F3",
        features={"type_change_count": 0, "max_null_rate_increase_pp": 30},
        evidence={"column_statistics": {"RatecodeID": {"null_rate_increase_pp": 30}}},
        incident_id="f3", timeout=5,
    )
    assert len(calls) == 2
    assert calls[0]["correction"] is None
    assert "type_change_count=0" in calls[1]["correction"]
    assert len(attempts) == 2
    assert attempts[0]["plan"]["action"] == "CONVERT_TYPE"  # Wrong plan retained for audit.
    assert final_plan["action"] == "MANUAL_REVIEW"
    assert proposal is None
    assert gate.startswith("SAFE_DEFERRAL")


def test_f3_persistent_wrong_cast_fails_closed_after_one_retry(monkeypatch):
    from pipefail.repair import generated_plan as prototype

    calls = []
    def fake_qwen(**kwargs):
        calls.append(kwargs)
        return plan(column="RatecodeID", source="float", target="int")

    monkeypatch.setattr(prototype, "propose_with_qwen", fake_qwen)
    final_plan, proposal, gate, attempts = prototype.generate_checked_plan(
        model="mock", predicted_label="F3",
        features={"type_change_count": 0, "max_null_rate_increase_pp": 30},
        evidence={}, incident_id="f3", timeout=5,
    )
    assert len(calls) == 2
    assert len(attempts) == 2
    assert proposal is None
    assert gate.startswith("DENIED")
    assert final_plan["action"] == "CONVERT_TYPE"  # Not silently rewritten.


def test_f2_valid_conversion_has_no_retry(monkeypatch):
    from pipefail.repair import generated_plan as prototype
    calls = []
    def fake_qwen(**kwargs):
        calls.append(kwargs)
        return plan()
    monkeypatch.setattr(prototype, "propose_with_qwen", fake_qwen)
    final_plan, proposal, gate, attempts = prototype.generate_checked_plan(
        model="mock", predicted_label="F2", features={"type_change_count": 1},
        evidence=evidence(), incident_id="f2", timeout=5,
    )
    assert len(calls) == 1
    assert proposal is not None
    assert gate.startswith("ELIGIBLE")
    assert len(attempts) == 1


def test_f2_reversed_direction_is_denied_with_actionable_feedback():
    proposal, msg = authorize_plan(
        plan=plan(source="double", target="string"),
        predicted_label="F2", evidence=evidence(), incident_id="reversed",
    )
    assert proposal is None
    assert "source_type=string" in msg
    assert "target_type=double" in msg


def test_f2_orientation_hint_is_candidate_to_reference():
    from pipefail.repair import generated_plan as prototype
    orientation = prototype._trusted_restoration_orientation(evidence())
    assert orientation == [{
        "column": "total_amount",
        "current_candidate_type": "string",
        "desired_reference_type": "double",
        "proposed_conversion_direction": "candidate -> reference",
    }]
    assert "zero null-rate" in prototype.SYSTEM_PROMPT


def test_f3_without_schemas_provides_no_type_conversion_hint():
    from pipefail.repair import generated_plan as prototype
    assert prototype._trusted_restoration_orientation({
        "column_statistics": {"RatecodeID": {"null_rate_increase_pp": 30}}
    }) == []


def test_f3_manual_review_with_invented_types_is_denied():
    proposed, msg = authorize_plan(
        plan=plan(action="MANUAL_REVIEW", column="RatecodeID", source="float", target="float"),
        predicted_label="F3", evidence={"column_statistics": {"RatecodeID": {"null_rate_increase_pp": 30}}},
        incident_id="f3-unverified-types",
    )
    assert proposed is None
    assert msg.startswith("DENIED")
    assert "source_type=null" in msg


def test_f3_unverified_type_metadata_triggers_one_retry(monkeypatch):
    from pipefail.repair import generated_plan as prototype
    calls = []
    def fake_qwen(**kwargs):
        calls.append(kwargs)
        if len(calls) == 1:
            return plan(action="MANUAL_REVIEW", column="RatecodeID", source="float", target="float")
        return plan(action="MANUAL_REVIEW", column="RatecodeID", source=None, target=None)
    monkeypatch.setattr(prototype, "propose_with_qwen", fake_qwen)
    final_plan, proposal, gate, attempts = prototype.generate_checked_plan(
        model="mock", predicted_label="F3",
        features={"type_change_count": 0, "max_null_rate_increase_pp": 30},
        evidence={}, incident_id="f3-metadata", timeout=5,
    )
    assert len(calls) == 2
    assert len(attempts) == 2
    assert attempts[0]["gate_decision"].startswith("DENIED")
    assert attempts[1]["gate_decision"].startswith("SAFE_DEFERRAL")
    assert final_plan["source_type"] is None
    assert final_plan["target_type"] is None
    assert proposal is None
    assert gate.startswith("SAFE_DEFERRAL")


def test_failed_corrective_request_preserves_rejected_plan(monkeypatch):
    from pipefail.repair import generated_plan as prototype

    calls = []

    def fake_qwen(**kwargs):
        calls.append(kwargs)

        if len(calls) == 1:
            return plan(
                column="RatecodeID",
                source="float",
                target="int",
            )

        raise TimeoutError("Simulated corrective request timeout")

    monkeypatch.setattr(
        prototype, "propose_with_qwen", fake_qwen
    )

    final_plan, proposal, gate, attempts = (
        prototype.generate_checked_plan(
            model="mock",
            predicted_label="F3",
            features={
                "type_change_count": 0,
                "max_null_rate_increase_pp": 30,
            },
            evidence={},
            incident_id="retry-timeout",
            timeout=5,
        )
    )

    assert len(calls) == 2
    assert len(attempts) == 2
    assert attempts[0]["gate_decision"].startswith("DENIED")
    assert attempts[0]["plan"]["action"] == "CONVERT_TYPE"
    assert attempts[1]["gate_decision"].startswith("FAIL_CLOSED")
    assert "TimeoutError" in attempts[1]["error"]
    assert proposal is None
    assert final_plan is None
    assert gate.startswith("FAIL_CLOSED")


def test_initial_request_failure_fails_closed(monkeypatch):
    from pipefail.repair import generated_plan as prototype

    def fake_qwen(**kwargs):
        raise ConnectionError("Simulated Ollama outage")

    monkeypatch.setattr(
        prototype, "propose_with_qwen", fake_qwen
    )

    final_plan, proposal, gate, attempts = (
        prototype.generate_checked_plan(
            model="mock",
            predicted_label="F2",
            features={"type_change_count": 1},
            evidence=evidence(),
            incident_id="initial-error",
            timeout=5,
        )
    )

    assert final_plan is None
    assert proposal is None
    assert gate.startswith("FAIL_CLOSED")
    assert len(attempts) == 1
    assert "ConnectionError" in attempts[0]["error"]
