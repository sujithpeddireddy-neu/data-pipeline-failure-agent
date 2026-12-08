"""PipeFail interactive demonstration dashboard."""

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


from demo.backend import (
    ARCHITECTURES,
    OUTPUT_ROOT,
    OLLAMA_MODEL,
    run_demo,
)

from demo.scenarios import SCENARIOS


# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="PipeFail | Pipeline Failure Agent",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown("""
<style>

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

[data-testid="stMetric"] {
    background-color: #1C2333;
    border: 1px solid #30394A;
    padding: 16px;
    border-radius: 12px;
}

[data-testid="stMetricValue"] {
    font-size: 1.6rem;
}

.stButton > button {
    border-radius: 8px;
    font-weight: 600;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# Session state
# --------------------------------------------------

if "demo_result" not in st.session_state:
    st.session_state.demo_result = None


# --------------------------------------------------
# Header
# --------------------------------------------------

st.title("🛡️ PipeFail")

st.markdown(
    "### Intelligent Data Pipeline Failure Diagnosis & Repair"
)

st.caption(
    "Northeastern University | CS 6170 Capstone | "
    "NYC TLC Data Pipeline"
)


# --------------------------------------------------
# Sidebar
# --------------------------------------------------

with st.sidebar:

    st.header("Configuration")

    architecture = st.selectbox(
        "Architecture",
        options=list(ARCHITECTURES),
        index=2,
        format_func=lambda x: ARCHITECTURES[x],
    )

    scenario_id = st.selectbox(
        "Incident scenario",
        options=list(SCENARIOS),
        format_func=lambda x: SCENARIOS[x]["title"],
    )

    selected = SCENARIOS[scenario_id]

    st.info(selected["description"])

    st.caption(
        f"Input source: {selected['source']}"
    )

    if architecture == "B3":
        st.success(f"Local model: {OLLAMA_MODEL}")
        st.caption("Inference through Ollama")
        st.caption(
            "Experimental B3: LightGBM classification "
            "with Qwen-generated repair planning."
        )

    run_button = st.button(
        "Run live diagnosis",
        type="primary",
        use_container_width=True,
    )

    if st.button(
        "Clear displayed results",
        use_container_width=True,
    ):
        st.session_state.demo_result = None

    st.divider()

    st.subheader("Safety policy")

    st.markdown("""
    - Sandbox-only repair execution
    - Deterministic repair safeguards
    - Mandatory human review
    - No production deployment
    - Isolated audit records
    """)

    st.divider()

    st.caption(
        "B2 Gemini is not enabled for live "
        "execution in this dashboard version."
    )


# --------------------------------------------------
# Execute real backend
# --------------------------------------------------

if run_button:

    st.session_state.demo_result = None

    with st.spinner(
        f"Running {ARCHITECTURES[architecture]}..."
    ):

        try:

            st.session_state.demo_result = run_demo(
                architecture,
                scenario_id,
            )

        except Exception as exc:

            st.error(
                f"Workflow execution failed: {exc}"
            )


result = st.session_state.demo_result


# --------------------------------------------------
# Tabs
# --------------------------------------------------

diagnosis_tab, repair_tab, comparison_tab, audit_tab = st.tabs([
    "Live Diagnosis",
    "Repair & Validation",
    "Model Comparison",
    "Audit Logs",
])


# --------------------------------------------------
# TAB 1: LIVE DIAGNOSIS
# --------------------------------------------------

with diagnosis_tab:

    if result is None:

        st.subheader("Selected incident")

        st.write(selected["description"])

        st.info(
            "Choose an architecture and incident "
            "from the sidebar, then click "
            "'Run live diagnosis'."
        )

        st.markdown("#### Expected behavior")

        st.write(selected["expected_outcome"])

    else:

        summary = result["summary"]
        audit = result["audit"]
        scenario = result["scenario"]

        st.subheader(summary["scenario_title"])

        st.caption(
            f"{summary['architecture_name']} | "
            f"{summary['execution_mode']} execution | "
            f"{summary['input_source']}"
        )

        if (
            architecture != summary["architecture"]
            or scenario_id != summary["scenario_id"]
        ):
            st.warning(
                "The sidebar selection has changed. "
                "Displayed results belong to the "
                "previous execution."
            )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Predicted failure",
            summary["predicted_label"],
        )

        c2.metric(
            "Expected failure",
            summary["expected_label"],
        )

        c3.metric(
            "Diagnosis",
            "Correct"
            if summary["diagnosis_correct"]
            else "Mismatch",
        )

        c4.metric(
            "Execution time",
            f"{summary['execution_seconds']:.2f}s",
        )

        st.divider()

        st.markdown("### Incident evidence")

        if result["candidate_data"] is not None:

            left, right = st.columns(2)

            with left:
                st.markdown("#### Reference data")
                st.dataframe(
                    result["reference_data"],
                    use_container_width=True,
                    hide_index=True,
                )

            with right:
                st.markdown("#### Candidate data")
                st.dataframe(
                    result["candidate_data"],
                    use_container_width=True,
                    hide_index=True,
                )

        raw = scenario["raw_evidence"]

        schema_diff = raw.get("schema_diff", {})

        changes = schema_diff.get("type_changes", [])

        if changes:

            st.markdown("#### Detected schema changes")

            st.dataframe(
                pd.DataFrame(changes),
                use_container_width=True,
                hide_index=True,
            )

        statistics = raw.get(
            "column_statistics", {}
        )

        if statistics:

            st.markdown("#### Data quality statistics")

            for column, stats in statistics.items():

                st.write(f"Column: **{column}**")

                n1, n2, n3 = st.columns(3)

                n1.metric(
                    "Reference null rate",
                    f"{stats['reference_null_rate'] * 100:.1f}%",
                )

                n2.metric(
                    "Candidate null rate",
                    f"{stats['candidate_null_rate'] * 100:.1f}%",
                )

                n3.metric(
                    "Null rate increase",
                    f"{stats['null_rate_increase_pp']:.1f} pp",
                )

                chart = pd.DataFrame({
                    "Null rate (%)": [
                        stats["reference_null_rate"] * 100,
                        stats["candidate_null_rate"] * 100,
                    ]
                }, index=["Reference", "Candidate"])

                st.bar_chart(chart)

        st.divider()

        st.markdown("### Model reasoning")

        lightgbm = audit.get("lightgbm")

        if lightgbm:

            l1, l2 = st.columns(2)

            l1.metric(
                "LightGBM prediction",
                lightgbm["label"],
            )

            l2.metric(
                "Uncalibrated model score",
                (
                    f"{lightgbm['score_uncalibrated']:.6f}"
                    if lightgbm.get("score_uncalibrated") is not None
                    else "Unavailable"
                ),
            )

            st.caption(
                "The model score is not a calibrated "
                "probability of correctness."
            )

        if "llm_generated_plan" in audit:

            st.markdown("### Qwen-generated repair plan")

            st.caption(
                "LightGBM identifies the failure class. "
                "Qwen generates a contextual repair plan. "
                "Independent safeguards determine whether it can execute."
            )

            plan = audit.get("llm_generated_plan") or {}

            if plan:

                p1, p2 = st.columns(2)

                p1.metric(
                    "Generated action",
                    plan.get("action") or "Unavailable",
                )

                p2.metric(
                    "Affected column",
                    plan.get("column") or "Not identified",
                )

                t1, t2 = st.columns(2)

                t1.metric(
                    "Current candidate type",
                    plan.get("source_type") or "Not applicable",
                )

                t2.metric(
                    "Required reference type",
                    plan.get("target_type") or "Not applicable",
                )

                st.markdown("#### Contextual reasoning")
                st.write(plan.get("reason") or "No reasoning returned.")

                st.markdown("#### LLM-proposed preconditions")

                for condition in plan.get("preconditions", []):
                    st.write("-", condition)

                st.caption(
                    "These are model-generated statements, "
                    "not independently verified facts."
                )

                with st.expander("Structured repair plan JSON"):
                    st.json(plan)

            else:

                st.error("No valid repair plan was generated.")

                if audit.get("error"):
                    st.write(audit["error"])

            st.divider()

            st.markdown("### Independent safety gate")

            gate = audit.get("gate_decision") or "FAIL_CLOSED"

            if gate.startswith("ELIGIBLE"):
                st.success(gate)
                st.caption(
                    "Eligible for sandbox testing only. "
                    "This does not authorize production deployment."
                )

            elif gate.startswith("SAFE_DEFERRAL"):
                st.warning(gate)

            else:
                st.error(gate)

            attempts = audit.get("llm_attempts", [])

            r1, r2 = st.columns(2)

            r1.metric("Recorded plan attempts", len(attempts))
            r2.metric(
                "Corrective retries",
                audit.get("llm_retry_count", 0),
            )

            st.markdown("#### Plan attempt history")

            if not attempts:
                st.info("No completed plan attempts were recorded.")

            for index, attempt in enumerate(attempts, start=1):

                decision = attempt.get(
                    "gate_decision", "Unknown"
                )

                with st.expander(
                    f"Attempt {index}: {decision.split(':')[0]}",
                    expanded=decision.startswith("DENIED"),
                ):

                    if decision.startswith("DENIED"):
                        st.error(decision)
                    elif decision.startswith("ELIGIBLE"):
                        st.success(decision)
                    else:
                        st.warning(decision)

                    st.json(attempt.get("plan"))

                    if attempt.get("error"):
                        st.write(attempt["error"])

        else:

            st.json(audit["diagnosis"])

        with st.expander("All 16 model input features"):

            features = pd.DataFrame(
                scenario["features"].items(),
                columns=["Feature", "Value"],
            )

            st.dataframe(
                features,
                use_container_width=True,
                hide_index=True,
            )

        with st.expander("Raw incident evidence"):
            st.json(raw)


# --------------------------------------------------
# TAB 2: REPAIR AND VALIDATION
# --------------------------------------------------

with repair_tab:

    if result is None:

        st.info("Run a diagnosis to view repair results.")

    else:

        summary = result["summary"]
        audit = result["audit"]

        st.subheader("Repair decision")

        st.caption(
            f"{summary['architecture_name']} | "
            f"{summary['scenario_title']}"
        )

        proposal = audit["proposal"]

        ollama = audit.get("ollama") or {}

        llm_action = ollama.get("recommended_action")

        final_action = proposal.get("action")

        a1, a2 = st.columns(2)

        a1.metric(
            "LLM-generated action",
            llm_action or "Not applicable",
        )

        a2.metric(
            "Authorized repair action",
            final_action or "Not available",
        )

        if llm_action and llm_action != final_action:

            st.warning(
                "Safety intervention: the deterministic "
                "repair layer selected a different action "
                "from the LLM recommendation."
            )

        st.write(
            "**Proposal status:**",
            summary["proposal_status"],
        )

        if "gate_decision" in audit:

            st.markdown("#### Independent authorization")

            gate = audit["gate_decision"]

            if gate.startswith("ELIGIBLE"):
                st.success(gate)

            elif gate.startswith("SAFE_DEFERRAL"):
                st.warning(gate)

            else:
                st.error(gate)

            st.write(
                "**Corrective retries:**",
                audit.get("llm_retry_count", 0),
            )

        st.markdown("#### Repair rationale")

        rationale = proposal.get("rationale") or []

        if isinstance(rationale, str):
            rationale = [rationale]

        for reason in rationale:
            st.write("-", reason)

        if proposal.get("parameters"):

            st.markdown("#### Repair parameters")
            st.json(proposal["parameters"])

        st.divider()

        st.markdown("### Sandbox execution and validation")

        s1, s2, s3 = st.columns(3)

        s1.metric(
            "Sandbox",
            summary["sandbox_status"] or "Not run",
        )

        s2.metric(
            "Validation",
            summary["validation_status"] or "Not run",
        )

        s3.metric(
            "Live data modified",
            "YES" if summary["live_data_modified"] else "NO",
        )

        if summary["validation_status"] == "PASSED":

            st.success(
                "The sandbox repair passed validation "
                "against the clean reference. "
                "No production repair has been approved."
            )

        elif str(summary["review_status"]).startswith(
            "BLOCKED"
        ):

            st.error(
                f"Repair blocked: "
                f"{summary['review_status']}"
            )

        elif final_action == "MANUAL_REVIEW":

            st.warning(
                "No automatic data-changing repair "
                "was executed. Human investigation "
                "is required."
            )

        if audit.get("sandbox"):

            with st.expander("Sandbox execution details"):
                st.json(audit["sandbox"])

        if audit.get("validation"):

            with st.expander("Validation details"):
                st.json(audit["validation"])

        st.divider()

        # --------------------------------------------------
        # Actual sandbox repair preview
        # --------------------------------------------------

        st.markdown("### Before and after repair")

        sandbox_result = audit.get("sandbox") or {}

        sandbox_path = sandbox_result.get("output_path")

        if (
            summary["sandbox_status"] == "SUCCEEDED"
            and sandbox_path
        ):

            import pyarrow.parquet as pq

            try:

                run_dir = Path(
                    summary["output_directory"]
                ).resolve()

                repaired_path = Path(
                    sandbox_path
                ).resolve()

                sandbox_root = (
                    run_dir / "sandbox"
                ).resolve()

                if not repaired_path.is_relative_to(
                    sandbox_root
                ):
                    raise ValueError(
                        "Unexpected sandbox output location."
                    )

                if not repaired_path.is_file():
                    raise FileNotFoundError(repaired_path)

                reference_path = Path(
                    result["scenario"]["reference_path"]
                )

                candidate_path = Path(
                    result["scenario"]["candidate_path"]
                )

                reference_table = pq.read_table(
                    reference_path
                )

                candidate_table = pq.read_table(
                    candidate_path
                )

                repaired_table = pq.read_table(
                    repaired_path
                )

                if summary["validation_status"] == "PASSED":

                    st.success(
                        "Validated sandbox output. "
                        "This is not a production repair."
                    )

                else:

                    st.warning(
                        "Sandbox output exists but has not "
                        "passed validation. Do not deploy."
                    )

                c1, c2, c3 = st.columns(3)

                with c1:

                    st.markdown("#### Clean reference")

                    st.dataframe(
                        reference_table.to_pandas(),
                        hide_index=True,
                        use_container_width=True,
                    )

                    st.caption(
                        f"Rows: {reference_table.num_rows}"
                    )

                with c2:

                    st.markdown("#### Original candidate")

                    st.dataframe(
                        candidate_table.to_pandas(),
                        hide_index=True,
                        use_container_width=True,
                    )

                    st.caption(
                        f"Rows: {candidate_table.num_rows}"
                    )

                with c3:

                    st.markdown("#### Repaired sandbox")

                    st.dataframe(
                        repaired_table.to_pandas(),
                        hide_index=True,
                        use_container_width=True,
                    )

                    st.caption(
                        f"Rows: {repaired_table.num_rows}"
                    )

                st.markdown("#### Schema comparison")

                def schema_types(table):

                    return {
                        field.name: str(field.type)
                        for field in table.schema
                    }

                reference_types = schema_types(
                    reference_table
                )

                candidate_types = schema_types(
                    candidate_table
                )

                repaired_types = schema_types(
                    repaired_table
                )

                columns = list(dict.fromkeys(
                    list(reference_types)
                    + list(candidate_types)
                    + list(repaired_types)
                ))

                schema_rows = []

                for column in columns:

                    expected = reference_types.get(
                        column, "Missing"
                    )

                    original = candidate_types.get(
                        column, "Missing"
                    )

                    repaired = repaired_types.get(
                        column, "Missing"
                    )

                    schema_rows.append({
                        "Column": column,
                        "Reference type": expected,
                        "Candidate type": original,
                        "Repaired type": repaired,
                        "Result": (
                            "Restored"
                            if original != expected
                            and repaired == expected
                            else "Unchanged"
                            if original == expected
                            and repaired == expected
                            else "Mismatch"
                        ),
                    })

                schema_df = pd.DataFrame(schema_rows)

                def highlight_schema(row):

                    styles = [""] * len(row)

                    if (
                        row["Candidate type"]
                        != row["Reference type"]
                    ):
                        styles[2] = (
                            "color: #FBBF24; "
                            "font-weight: bold"
                        )

                    if row["Result"] == "Restored":

                        styles[3] = (
                            "color: #4ADE80; "
                            "font-weight: bold"
                        )

                        styles[4] = (
                            "color: #4ADE80; "
                            "font-weight: bold"
                        )

                    elif row["Result"] == "Mismatch":

                        styles[4] = "color: #F87171"

                    return styles

                st.dataframe(
                    schema_df.style.apply(
                        highlight_schema,
                        axis=1,
                    ),
                    hide_index=True,
                    use_container_width=True,
                )

                schema_matches = (
                    repaired_table.schema.equals(
                        reference_table.schema,
                        check_metadata=True,
                    )
                )

                values_match = repaired_table.equals(
                    reference_table
                )

                v1, v2, v3 = st.columns(3)

                v1.metric(
                    "Schema matches reference",
                    "YES" if schema_matches else "NO",
                )

                v2.metric(
                    "Values match reference",
                    "YES" if values_match else "NO",
                )

                v3.metric(
                    "Row count preserved",
                    "YES"
                    if repaired_table.num_rows
                    == candidate_table.num_rows
                    else "NO",
                )

                st.download_button(
                    "Download sandbox trial Parquet",
                    data=repaired_path.read_bytes(),
                    file_name=repaired_path.name,
                    mime="application/octet-stream",
                )

                st.caption(
                    "The downloadable file is an isolated "
                    "sandbox trial, not an approved "
                    "production dataset."
                )

            except Exception as exc:

                st.error(
                    f"Unable to display sandbox preview: {exc}"
                )

        elif summary["sandbox_status"] == "FAILED":

            st.warning(
                "No repaired data is available because "
                "the sandbox conversion failed."
            )

        else:

            st.info(
                "No sandbox repair was executed "
                "for this incident."
            )

        st.divider()

        st.markdown("### Data integrity checks")

        for label, key in [
            ("Original candidate", "candidate_unchanged"),
            ("Clean reference", "reference_unchanged"),
        ]:

            value = summary.get(key)

            if value is True:
                st.success(f"{label}: SHA-256 unchanged")

            elif value is False:
                st.error(f"{label}: integrity check failed")

            else:
                st.caption(f"{label}: not applicable")

        st.markdown("### Human review")

        from datetime import datetime, timezone
        import hashlib

        st.write(
            "**System review status:**",
            summary["review_status"],
        )

        approval_allowed = (
            summary["sandbox_status"] == "SUCCEEDED"
            and summary["validation_status"] == "PASSED"
            and summary["review_status"] == "PENDING_HUMAN_REVIEW"
            and summary["candidate_unchanged"] is True
            and summary["reference_unchanged"] is True
            and summary["live_data_modified"] is False
        )

        if not summary["human_approval_required"]:

            st.info(
                "No human approval is required "
                "for this incident."
            )

        else:

            run_dir = Path(
                summary["output_directory"]
            ).resolve()

            review_path = run_dir / "human_review.json"

            review_key = hashlib.sha256(
                str(run_dir).encode()
            ).hexdigest()[:16]

            if approval_allowed:

                st.success(
                    "Sandbox execution, validation and "
                    "original-file integrity checks passed. "
                    "The sandbox trial is eligible for review."
                )

            else:

                st.warning(
                    "Approval is unavailable because the "
                    "required safety checks have not all passed. "
                    "Reject or escalate this incident."
                )

            if not review_path.exists():

                decisions = []

                if approval_allowed:

                    decisions.append(
                        "APPROVE_SANDBOX_REPAIR"
                    )

                decisions.extend([
                    "REJECT_REPAIR",
                    "ESCALATE_FOR_INVESTIGATION",
                ])

                with st.form(
                    key=f"human_review_{review_key}"
                ):

                    reviewer = st.text_input(
                        "Reviewer name",
                        placeholder="Enter reviewer name",
                        max_chars=100,
                    )

                    decision = st.radio(
                        "Reviewer decision",
                        options=decisions,
                        index=None,
                        format_func=lambda value: {
                            "APPROVE_SANDBOX_REPAIR":
                                "Approve sandbox repair",
                            "REJECT_REPAIR":
                                "Reject repair proposal",
                            "ESCALATE_FOR_INVESTIGATION":
                                "Escalate for investigation",
                        }[value],
                    )

                    notes = st.text_area(
                        "Reviewer notes",
                        placeholder=(
                            "Explain the reason "
                            "for your decision..."
                        ),
                        max_chars=2000,
                    )

                    acknowledged = st.checkbox(
                        "I understand that this decision "
                        "does not deploy changes to production."
                    )

                    submitted = st.form_submit_button(
                        "Record review decision",
                        type="primary",
                        use_container_width=True,
                    )

                if submitted:

                    if (
                        not reviewer.strip()
                        or not notes.strip()
                        or decision is None
                        or not acknowledged
                    ):

                        st.error(
                            "Complete all review fields "
                            "and acknowledge the safety policy."
                        )

                    elif (
                        decision == "APPROVE_SANDBOX_REPAIR"
                        and not approval_allowed
                    ):

                        st.error(
                            "Approval blocked by safety policy."
                        )

                    else:

                        review_record = {
                            "reviewer": reviewer.strip(),
                            "decision": decision,
                            "notes": notes.strip(),
                            "timestamp_utc": datetime.now(
                                timezone.utc
                            ).isoformat(),
                            "architecture": summary["architecture"],
                            "scenario_id": summary["scenario_id"],
                            "predicted_label":
                                summary["predicted_label"],
                            "repair_action":
                                summary["repair_action"],
                            "system_review_status":
                                summary["review_status"],
                            "sandbox_status":
                                summary["sandbox_status"],
                            "validation_status":
                                summary["validation_status"],
                            "candidate_unchanged":
                                summary["candidate_unchanged"],
                            "reference_unchanged":
                                summary["reference_unchanged"],
                            "approval_allowed":
                                approval_allowed,
                            "production_deployed": False,
                            "live_data_modified": False,
                            "review_scope":
                                "SANDBOX_RESEARCH_DEMO_ONLY",
                        }

                        try:

                            with review_path.open(
                                "x", encoding="utf-8"
                            ) as file:

                                json.dump(
                                    review_record,
                                    file,
                                    indent=2,
                                )

                            st.rerun()

                        except FileExistsError:

                            st.warning(
                                "A review has already "
                                "been recorded for this run."
                            )

                        except OSError as exc:

                            st.error(
                                f"Unable to save review: {exc}"
                            )

            if review_path.exists():

                try:

                    recorded = json.loads(
                        review_path.read_text()
                    )

                    recorded_decision = recorded["decision"]

                    if (
                        recorded_decision
                        == "APPROVE_SANDBOX_REPAIR"
                    ):

                        st.success(
                            "Sandbox repair approved "
                            "by the demo reviewer."
                        )

                    elif recorded_decision == "REJECT_REPAIR":

                        st.error(
                            "Repair proposal rejected "
                            "by the demo reviewer."
                        )

                    else:

                        st.warning(
                            "Incident escalated "
                            "for further investigation."
                        )

                    h1, h2 = st.columns(2)

                    h1.metric(
                        "Recorded decision",
                        {
                            "APPROVE_SANDBOX_REPAIR": "APPROVED",
                            "REJECT_REPAIR": "REJECTED",
                            "ESCALATE_FOR_INVESTIGATION":
                                "ESCALATED",
                        }.get(
                            recorded_decision,
                            recorded_decision,
                        ),
                    )

                    h2.metric(
                        "Production deployed",
                        "NO",
                    )

                    st.write(
                        "**Reviewer:**",
                        recorded["reviewer"],
                    )

                    st.write(
                        "**Reviewer notes:**",
                        recorded["notes"],
                    )

                    st.caption(
                        "Recorded at: "
                        + recorded["timestamp_utc"]
                    )

                    with st.expander("Review audit record"):

                        st.json(recorded)

                    st.download_button(
                        "Download human review JSON",
                        data=review_path.read_bytes(),
                        file_name="human_review.json",
                        mime="application/json",
                        key=f"download_review_{review_key}",
                    )

                    st.caption(
                        "This review is stored separately "
                        "from the original execution audit. "
                        "Run a new diagnosis to record "
                        "another review."
                    )

                except (OSError, ValueError, KeyError) as exc:

                    st.error(
                        f"Unable to load review record: {exc}"
                    )

            st.info(
                "Human review records a demonstration "
                "decision only. No production deployment "
                "or additional repair execution is performed."
            )


# --------------------------------------------------
# TAB 3: MODEL COMPARISON
# --------------------------------------------------

with comparison_tab:

    st.subheader("Recorded architecture evaluation")

    st.warning(
        "Historical benchmark: B3 results below refer to the "
        "original LightGBM + Qwen diagnosis architecture. "
        "The experimental generated repair-plan workflow "
        "used in the live demo has not been evaluated "
        "across the full benchmark."
    )





    st.caption(
        "Previously measured synthetic benchmark results, "
        "not results from the current live incident."
    )

    b3_results = ROOT / "docs/b3_results"

    metric_files = {
        "Smoke validation": "smoke_metrics.json",
        "Full validation": "full_validation_metrics.json",
        "Full test": "full_test_metrics.json",
    }

    split = st.selectbox(
        "Evaluation dataset",
        options=list(metric_files),
        index=2,
    )

    def read_metrics(relative_path):
        return json.loads(
            (ROOT / relative_path).read_text()
        )

    try:

        b3 = read_metrics(
            "docs/b3_results/" + metric_files[split]
        )

        b2 = read_metrics(
            "docs/b2_results/metrics.json"
        )

        b0 = read_metrics(
            "docs/experiments/walkthrough_v1/b0/b0_metrics.json"
        )

        b1 = read_metrics(
            "docs/experiments/walkthrough_v1/lightgbm/metrics.json"
        )

        total = b3["total_incidents"]

        is_smoke = split == "Smoke validation"

        if is_smoke:

            # Previously recorded B0 smoke result: 12/14.
            b0_accuracy = 12 / 14
            b0_deferrals = 0
            b1_accuracy = b3["b1_accuracy"]

        else:

            split_key = (
                "val" if split == "Full validation"
                else "test"
            )

            b0_split = next(
                item for item in b0["splits"]
                if item["split"] == split_key
            )

            b0_accuracy = b0_split["diagnosis"]["accuracy"]

            b0_deferrals = b0_split["diagnosis"]["unknown_count"]

            b1_accuracy = b1[split_key]["accuracy"]

            assert b0_split["rows"] == total
            assert b1[split_key]["n_samples"] == total

        m1, m2, m3, m4 = st.columns(4)

        m1.metric("Evaluation incidents", total)

        m2.metric(
            "Original B3 diagnosis accuracy",
            f"{b3['b3_accuracy'] * 100:.2f}%"
        )

        m3.metric(
            "B3 coverage",
            f"{b3['b3_coverage'] * 100:.2f}%"
        )

        m4.metric(
            "Mean B3 latency",
            f"{b3['average_latency_seconds']:.2f}s"
        )

        st.markdown("### Diagnosis accuracy")

        rows = [
            {
                "Architecture": "B0 - Rule-based",
                "Accuracy": b0_accuracy * 100,
                "Incidents": total,
                "Coverage": (1 - b0_deferrals / total) * 100,
                "Deferrals": b0_deferrals,
                "Mean latency (s)": None,
            },
            {
                "Architecture": "B1 - LightGBM",
                "Accuracy": b1_accuracy * 100,
                "Incidents": total,
                "Coverage": None,
                "Deferrals": None,
                "Mean latency (s)": None,
            },
        ]

        if is_smoke:

            assert b2["total_incidents"] == total

            rows.append({
                "Architecture": "B2 - Gemini",
                "Accuracy": b2["b2_accuracy"] * 100,
                "Incidents": b2["total_incidents"],
                "Coverage": b2["b2_coverage"] * 100,
                "Deferrals": b2["b2_deferrals"],
                "Mean latency (s)": b2["average_latency_seconds"],
            })

        else:

            rows.append({
                "Architecture": "B2 - Gemini",
                "Accuracy": None,
                "Incidents": None,
                "Coverage": None,
                "Deferrals": None,
                "Mean latency (s)": None,
            })

        rows.append({
            "Architecture": "B3 - Local Qwen (original)",
            "Accuracy": b3["b3_accuracy"] * 100,
            "Incidents": total,
            "Coverage": b3["b3_coverage"] * 100,
            "Deferrals": b3["b3_deferrals"],
            "Mean latency (s)": b3["average_latency_seconds"],
        })

        comparison = pd.DataFrame(rows)

        import altair as alt

        chart_data = comparison.dropna(
            subset=["Accuracy"]
        )

        bars = alt.Chart(chart_data).mark_bar(
            cornerRadiusEnd=5,
            size=35,
        ).encode(
            x=alt.X(
                "Accuracy:Q",
                title="Diagnosis accuracy (%)",
                scale=alt.Scale(domain=[0, 110]),
            ),
            y=alt.Y(
                "Architecture:N",
                sort=None,
                title=None,
            ),
            color=alt.condition(
                alt.datum.Architecture == "B3 - Local Qwen (original)",
                alt.value("#22C55E"),
                alt.value("#60A5FA"),
            ),
            tooltip=[
                "Architecture",
                alt.Tooltip("Accuracy:Q", format=".2f"),
                "Incidents",
            ],
        )

        labels = alt.Chart(chart_data).mark_text(
            align="left",
            dx=7,
            fontSize=13,
            color="#E5E7EB",
            fontWeight="bold",
        ).encode(
            x="Accuracy:Q",
            y=alt.Y("Architecture:N", sort=None),
            text=alt.Text("Accuracy:Q", format=".2f"),
        )

        st.altair_chart(
            (bars + labels).properties(height=240),
            use_container_width=True,
        )

        display = comparison.copy()

        for column in ["Accuracy", "Coverage"]:

            display[column] = display[column].map(
                lambda value:
                f"{value:.2f}%"
                if pd.notna(value)
                else "N/A"
            )

        for column in ["Incidents", "Deferrals"]:

            display[column] = display[column].map(
                lambda value:
                str(int(value))
                if pd.notna(value)
                else "N/A"
            )

        display["Mean latency (s)"] = (
            display["Mean latency (s)"].map(
                lambda value:
                f"{value:.2f}"
                if pd.notna(value)
                else "N/A"
            )
        )

        st.dataframe(
            display,
            hide_index=True,
            use_container_width=True,
        )

        st.caption(
            "N/A indicates a metric was not measured, "
            "not reported, or the architecture was not evaluated."
        )

        if is_smoke:

            st.caption(
                "B0 smoke accuracy is from the earlier recorded "
                "smoke evaluation: 12 correct diagnoses out of 14."
            )

            st.warning(
                "The smoke evaluation contains only 14 incidents. "
                "B2 used an earlier prompt version and experienced "
                "cloud API failures. This is not a controlled "
                "comparison of LLM capabilities."
            )

        else:

            st.info(
                "B2 Gemini was not evaluated on this full split. "
                "B1 and B3 achieved the same diagnosis accuracy."
            )

        st.divider()

        st.markdown("### Operational reliability")

        r1, r2, r3, r4 = st.columns(4)

        r1.metric("B3 deferrals", b3["b3_deferrals"])

        r2.metric(
            "B3 request failures",
            b3["api_failures"]
        )

        r3.metric(
            "B3 retried incidents",
            b3["retried_incidents"]
        )

        r4.metric(
            "Live data modifications",
            b3["live_data_modified_count"]
        )

        if is_smoke:

            st.markdown("#### Cloud vs local inference")

            latency = pd.DataFrame({
                "Architecture": [
                    "B2 - Gemini",
                    "B3 - Local Qwen (original)",
                ],
                "Mean latency (s)": [
                    b2["average_latency_seconds"],
                    b3["average_latency_seconds"],
                ],
            })

            latency_chart = alt.Chart(latency).mark_bar(
                cornerRadiusEnd=5,
                size=35,
            ).encode(
                x=alt.X(
                    "Mean latency (s):Q",
                    title="Mean latency in seconds",
                ),
                y=alt.Y(
                    "Architecture:N",
                    sort=None,
                    title=None,
                ),
                color=alt.condition(
                    alt.datum.Architecture == "B3 - Local Qwen (original)",
                    alt.value("#22C55E"),
                    alt.value("#60A5FA"),
                ),
                tooltip=[
                    "Architecture",
                    alt.Tooltip(
                        "Mean latency (s):Q",
                        format=".2f"
                    ),
                ],
            ).properties(height=130)

            st.altair_chart(
                latency_chart,
                use_container_width=True,
            )

            speedup = (
                b2["average_latency_seconds"]
                / b3["average_latency_seconds"]
            )

            p1, p2, p3 = st.columns(3)

            p1.metric(
                "Observed latency ratio",
                f"{speedup:.2f}x"
            )

            p2.metric(
                "B2 API failures",
                b2["api_failures"]
            )

            p3.metric(
                "B3 request failures",
                b3["api_failures"]
            )

            st.caption(
                "Observed run-level latency includes API "
                "errors and retries. It is not a controlled "
                "hardware or model-speed benchmark."
            )

        with st.expander("Full recorded metrics"):

            st.markdown("**B3 metrics**")
            st.json(b3)

            if is_smoke:
                st.markdown("**B2 metrics**")
                st.json(b2)

            else:
                st.markdown("**B0 metrics**")
                st.json(b0_split)

                st.markdown("**B1 metrics**")
                st.json(b1[split_key])

    except (OSError, ValueError, KeyError, AssertionError) as exc:

        st.error(
            f"Unable to load consistent recorded metrics: {exc}"
        )

    st.divider()

    st.markdown("### Architecture trade-offs")

    tradeoffs = pd.DataFrame([
        {
            "Architecture": "B0 - Rule-based",
            "Strength": "Transparent deterministic decisions",
            "Limitation": "Fixed thresholds can miss failures",
            "Dashboard mode": "Live",
        },
        {
            "Architecture": "B1 - LightGBM",
            "Strength": "Structured ML classification",
            "Limitation": "Limited contextual reasoning",
            "Dashboard mode": "Live",
        },
        {
            "Architecture": "B2 - Gemini",
            "Strength": "Contextual cloud LLM reasoning",
            "Limitation": "API availability, quotas and latency",
            "Dashboard mode": "Recorded results only",
        },
        {
            "Architecture": "B3 - Local Qwen (original)",
            "Strength": "Local contextual reasoning without cloud APIs",
            "Limitation": "Local compute cost and potentially unsafe suggestions",
            "Dashboard mode": "Live",
        },
    ])

    st.dataframe(
        tradeoffs,
        hide_index=True,
        use_container_width=True,
    )

    st.divider()

    st.markdown("### Generalization limitations")

    overlap_path = (
        b3_results / "feature_overlap_summary.json"
    )

    if overlap_path.exists():

        overlap = json.loads(overlap_path.read_text())

        seen = overlap["seen"]["incidents"]
        unseen = overlap["unseen"]["incidents"]

        overlap_total = seen + unseen

        o1, o2 = st.columns(2)

        o1.metric(
            "Previously seen feature vectors",
            f"{seen / overlap_total * 100:.2f}%"
        )

        o2.metric(
            "Unseen feature vectors",
            f"{unseen / overlap_total * 100:.2f}%"
        )

        overlap_table = pd.DataFrame([
            {
                "Feature vectors": group.title(),
                "Incidents": overlap[group]["incidents"],
                "B1 accuracy (%)":
                    overlap[group]["b1_accuracy"] * 100,
                "B3 accuracy (%)":
                    overlap[group]["b3_accuracy"] * 100,
            }
            for group in ["seen", "unseen"]
        ])

        st.dataframe(
            overlap_table,
            hide_index=True,
            use_container_width=True,
        )

        st.caption(
            "Feature overlap is measured on the full test "
            "split, independently of the selected dataset above."
        )

    st.warning(
        "The benchmark is synthetic. Exact feature-vector "
        "overlap exists between training and test data. "
        "Unseen test vectors cover only F3, F4 and F5. "
        "The test split was previously inspected. "
        "Real-world generalization and aggregate repair "
        "success have not been established."
    )

    st.info(
        "Diagnosis accuracy does not measure repair success. "
        "All data-changing repairs remain sandbox-only "
        "and require human review."
    )


# --------------------------------------------------
# TAB 4: AUDIT LOGS
# --------------------------------------------------

with audit_tab:

    st.subheader("Execution audit records")

    if result is not None:

        st.markdown("#### Current execution")

        st.json(result["summary"])

        audit_json = json.dumps(
            result["audit"],
            indent=2,
            default=str,
        )

        st.download_button(
            "Download current audit JSON",
            data=audit_json,
            file_name=(
                result["audit"]["incident_id"]
                + "_audit.json"
            ),
            mime="application/json",
        )

        with st.expander("Full current audit"):
            st.json(result["audit"])

    st.divider()

    st.markdown("#### Previous executions")

    records = []

    if OUTPUT_ROOT.exists():

        for path in OUTPUT_ROOT.glob(
            "*/demo_summary.json"
        ):

            try:

                record = json.loads(
                    path.read_text()
                )

                record["run"] = path.parent.name

                records.append(record)

            except (OSError, ValueError):
                continue

    if records:

        history = pd.DataFrame(records)

        columns = [
            "run",
            "architecture",
            "scenario_id",
            "predicted_label",
            "diagnosis_correct",
            "repair_action",
            "validation_status",
            "review_status",
            "live_data_modified",
            "execution_seconds",
        ]

        st.dataframe(
            history[columns],
            use_container_width=True,
            hide_index=True,
        )

    else:

        st.info("No previous executions found.")


# --------------------------------------------------
# Footer
# --------------------------------------------------

st.divider()

st.caption(
    "PipeFail | Research prototype | "
    "Synthetic demonstration inputs | "
    "No autonomous production repairs"
)
