"""Connect the Streamlit demo to existing PipeFail workflows."""

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

import pyarrow.parquet as pq

from demo.scenarios import SCENARIOS, prepare_scenario

from pipefail.diagnosis.lightgbm_runbook import LightGBMRunbook
from demo.generated_plan_adapter import run_generated_plan_demo

from pipefail.workflows.orchestrator import run_b0_workflow
from pipefail.workflows.lightgbm_workflow import run_lightgbm_workflow


ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = (
    ROOT / "docs/experiments/walkthrough_v1/lightgbm"
)

OUTPUT_ROOT = ROOT / "results/streamlit_demo"

OLLAMA_MODEL = os.getenv(
    "OLLAMA_MODEL", "qwen2.5:7b"
)


ARCHITECTURES = {
    "B0": "B0 - Rule-based baseline",
    "B1": "B1 - LightGBM + Runbook",
    "B3": "B3 - LightGBM + Qwen Generated Repair Plan",
}


FAILURE_LABELS = {
    "CLEAN": "No detected failure",
    "NONE": "No detected failure",
    "F1": "Schema change",
    "F2": "Type mismatch",
    "F3": "Null spike",
    "F4": "Row loss",
    "F5": "Invalid values",
    "F6": "Missing or late file",
    "UNKNOWN": "Insufficient evidence",
}


def sha256(path):
    """Calculate a file integrity hash."""

    if path is None:
        return None

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def load_recommender():
    """Load the existing frozen LightGBM model."""

    model_path = MODEL_DIR / "model.txt"
    manifest_path = MODEL_DIR / "run_manifest.json"

    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)

    return LightGBMRunbook(
        model_path,
        manifest_path,
    )


def read_parquet_preview(path):
    """Read a small preview of the synthetic input."""

    if path is None:
        return None

    return pq.read_table(path).to_pandas()


def run_demo(architecture, scenario_id):
    """Execute a real workflow using a prepared scenario."""

    if architecture not in ARCHITECTURES:
        raise ValueError(
            f"Unsupported architecture: {architecture}"
        )

    if scenario_id not in SCENARIOS:
        raise ValueError(
            f"Unknown scenario: {scenario_id}"
        )

    OUTPUT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    output_dir = Path(
        tempfile.mkdtemp(
            prefix=f"{architecture.lower()}_",
            dir=OUTPUT_ROOT,
        )
    )

    scenario = prepare_scenario(
        scenario_id,
        output_dir,
    )

    candidate_path = scenario["candidate_path"]
    reference_path = scenario["reference_path"]

    candidate_before = sha256(candidate_path)
    reference_before = sha256(reference_path)

    incident_id = (
        f"{architecture.lower()}-"
        f"{scenario_id.replace('_', '-')}"
    )

    common_args = {
        "incident_id": incident_id,
        "features": scenario["features"],
        "raw_evidence": scenario["raw_evidence"],
        "output_dir": output_dir,
        "candidate_parquet": candidate_path,
        "clean_reference_parquet": reference_path,
    }

    start = time.perf_counter()

    if architecture == "B0":

        audit = run_b0_workflow(
            **common_args
        )

    elif architecture == "B1":

        recommender = load_recommender()

        audit = run_lightgbm_workflow(
            recommender=recommender,
            **common_args,
        )

    elif architecture == "B3":

        recommender = load_recommender()

        audit = run_generated_plan_demo(
            recommender=recommender,
            scenario=scenario,
            scenario_id=scenario_id,
            incident_id=incident_id,
            output_dir=output_dir,
            model=OLLAMA_MODEL,
        )

    elapsed = round(
        time.perf_counter() - start,
        3,
    )

    diagnosis = audit["diagnosis"]
    proposal = audit["proposal"]

    sandbox = audit.get("sandbox") or {}
    validation = audit.get("validation") or {}

    predicted_label = diagnosis["failure_type"]

    if predicted_label == "NONE":
        predicted_label = "CLEAN"

    expected_label = scenario["metadata"][
        "expected_label"
    ]

    summary = {
        "architecture": architecture,
        "architecture_name": ARCHITECTURES[
            architecture
        ],
        "scenario_id": scenario_id,
        "scenario_title": scenario["metadata"][
            "title"
        ],
        "input_source": scenario["metadata"][
            "source"
        ],
        "execution_mode": "LIVE",
        "expected_label": expected_label,
        "predicted_label": predicted_label,
        "failure_description": FAILURE_LABELS.get(
            predicted_label,
            predicted_label,
        ),
        "diagnosis_correct": (
            predicted_label == expected_label
        ),
        "affected_column": diagnosis.get(
            "affected_column"
        ),
        "recommended_action": diagnosis.get(
            "recommended_action"
        ),
        "repair_action": proposal.get("action"),
        "proposal_status": proposal.get("status"),
        "sandbox_status": sandbox.get("status"),
        "validation_status": validation.get(
            "status"
        ),
        "review_status": audit.get(
            "review_status"
        ),
        "human_approval_required": proposal.get(
            "human_approval_required"
        ),
        "live_data_modified": audit[
            "live_data_modified"
        ],
        "candidate_unchanged": (
            sha256(candidate_path) == candidate_before
            if candidate_path is not None
            else None
        ),
        "reference_unchanged": (
            sha256(reference_path) == reference_before
            if reference_path is not None
            else None
        ),
        "execution_seconds": elapsed,
        "output_directory": str(output_dir),
    }

    with (output_dir / "demo_summary.json").open(
        "x", encoding="utf-8"
    ) as file:
        json.dump(
            summary,
            file,
            indent=2,
            default=str,
        )

    return {
        "summary": summary,
        "audit": audit,
        "scenario": scenario,
        "candidate_data": read_parquet_preview(
            candidate_path
        ),
        "reference_data": read_parquet_preview(
            reference_path
        ),
    }
