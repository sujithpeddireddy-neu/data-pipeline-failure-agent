"""Real local LLM F2 sandbox repair demonstration."""

import hashlib
import json
import tempfile
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from pipefail.diagnosis.lightgbm_runbook import LightGBMRunbook
from pipefail.diagnosis.ollama_agent import OllamaAgent
from pipefail.workflows.ollama_workflow import run_ollama_workflow


model_dir = Path(
    "results/smoke_runs/20261204T174157Z/lightgbm"
)

data_dir = Path("tests/fixtures/smoke_test")

rec = LightGBMRunbook(
    model_dir / "model.txt",
    model_dir / "run_manifest.json",
)

agent = OllamaAgent("qwen2.5:7b")

df = pd.read_csv(data_dir / "train.csv")
row = df[df["label"] == "F2"].iloc[0]

features = {
    k: row[k] for k in rec.feature_names
}

base = Path("results/ollama_f2_repair")
base.mkdir(parents=True, exist_ok=True)

output = Path(
    tempfile.mkdtemp(prefix="run_", dir=base)
)

reference_path = output / "reference.parquet"
candidate_path = output / "candidate.parquet"

reference = pa.table({
    "trip_distance": pa.array(
        [1.0, 3.5, 2.25], type=pa.float64()
    ),
    "total_amount": pa.array(
        [12.50, 20.25, 16.75], type=pa.float64()
    ),
})

candidate = pa.table({
    "trip_distance": reference["trip_distance"],
    "total_amount": reference["total_amount"].cast(
        pa.string()
    ),
})

pq.write_table(reference, reference_path)
pq.write_table(candidate, candidate_path)

raw_evidence = {
    "reference": {
        "exists": True,
        "row_count": 3,
        "schema": {
            "trip_distance": "double",
            "total_amount": "double",
        },
    },
    "candidate": {
        "exists": True,
        "row_count": 3,
        "schema": {
            "trip_distance": "double",
            "total_amount": "string",
        },
    },
    "schema_diff": {
        "missing_columns": [],
        "added_columns": [],
        "type_changes": [
            {"column": "total_amount"}
        ],
    },
}


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


candidate_before = sha256(candidate_path)
reference_before = sha256(reference_path)

audit = run_ollama_workflow(
    recommender=rec,
    ollama=agent,
    incident_id="b3-f2-live-demo",
    features=features,
    raw_evidence=raw_evidence,
    output_dir=output,
    candidate_parquet=candidate_path,
    clean_reference_parquet=reference_path,
)

summary = {
    "test_mode": "REAL_LOCAL_LLM",
    "model": agent.model,
    "cloud_api_requests": 0,
    "local_api_requests": agent.last_attempts,
    "lightgbm_diagnosis": audit["lightgbm"]["label"],
    "ollama_diagnosis": audit["ollama"]["failure_type"],
    "ollama_recommended_action":
        audit["ollama"]["recommended_action"],
    "affected_column": audit["ollama"]["affected_column"],
    "repair_action": audit["proposal"]["action"],
    "proposal_status": audit["proposal"]["status"],
    "sandbox_status":
        (audit.get("sandbox") or {}).get("status"),
    "validation_status":
        (audit.get("validation") or {}).get("status"),
    "review_status": audit["review_status"],
    "live_data_modified": audit["live_data_modified"],
    "candidate_unchanged":
        sha256(candidate_path) == candidate_before,
    "reference_unchanged":
        sha256(reference_path) == reference_before,
    "latency_seconds": agent.last_latency_seconds,
}

(output / "summary.json").write_text(
    json.dumps(summary, indent=2)
)

print("\nF2 END-TO-END RESULTS")
print(json.dumps(summary, indent=2))
print("\nResults saved to:", output)

assert summary["candidate_unchanged"]
assert summary["reference_unchanged"]
assert not summary["live_data_modified"]

assert summary["ollama_diagnosis"] == "F2"
assert summary["affected_column"] == "total_amount"
assert summary["repair_action"] == "CONVERT_TYPE"
assert summary["proposal_status"] == "SANDBOX_ELIGIBLE"
assert summary["sandbox_status"] == "SUCCEEDED"
assert summary["validation_status"] == "PASSED"
assert summary["review_status"] == "PENDING_HUMAN_REVIEW"

print("\nPASS: Real local LLM F2 repair verified.")
