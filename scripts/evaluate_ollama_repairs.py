"""B1/B3 diagnosis and operational reliability evaluation."""

import argparse
import csv
import json
import os
from pathlib import Path
from statistics import mean, median

import pandas as pd

from pipefail.diagnosis.lightgbm_runbook import LightGBMRunbook
from pipefail.diagnosis.ollama_agent import OllamaAgent
from pipefail.workflows.ollama_workflow import run_ollama_workflow


def main():

    p = argparse.ArgumentParser()

    p.add_argument("--model-dir", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--model", default=os.getenv("OLLAMA_MODEL", "qwen2.5:7b"))
    p.add_argument(
        "--split",
        choices=("train", "val", "test"),
        default="val",
    )
    p.add_argument("--limit", type=int, default=10)
    p.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/ollama_evaluation"),
    )

    a = p.parse_args()

    if not a.model or a.limit < 1:
        p.error("Specify Ollama model and positive limit")

    rec = LightGBMRunbook(
        a.model_dir / "model.txt",
        a.model_dir / "run_manifest.json",
    )

    agent = OllamaAgent(a.model)

    df = pd.read_csv(
        a.data_dir / f"{a.split}.csv"
    ).head(a.limit)

    if df.empty:
        p.error("No incidents available for evaluation")

    rows = []
    total = len(df)

    print("=" * 60)
    print("B1 VS B3 EVALUATION")
    print("Ollama model:", a.model)
    print("Dataset:", a.data_dir)
    print("Split:", a.split)
    print("Total incidents:", total)
    print("=" * 60)

    for i, row in enumerate(df.to_dict("records")):

        incident = f"b3-{a.split}-{i:04d}"

        print(
            f"\n[{i + 1}/{total}] Evaluating {incident}",
            flush=True,
        )

        features = {
            k: row[k] for k in rec.feature_names
        }

        b1, _ = rec.recommend(features, incident)

        b1label = (
            "CLEAN"
            if b1.failure_type.value == "NONE"
            else b1.failure_type.value
        )

        result = run_ollama_workflow(
            recommender=rec,
            ollama=agent,
            incident_id=incident,
            features=features,
            output_dir=a.output_dir / "audits",
        )

        b3label = result["diagnosis"]["failure_type"]

        if b3label == "NONE":
            b3label = "CLEAN"

        api = result.get("api_metrics", {})

        attempts = api.get("attempts") or 0
        latency = api.get("latency_seconds")
        request_errors = api.get("request_errors", [])

        deferred = b3label == "UNKNOWN"

        workflow_error = (
            result["review_status"] == "BLOCKED_OLLAMA_ERROR"
        )

        api_failure = bool(
            workflow_error
            and request_errors
            and request_errors[-1]["attempt"] == attempts
        )

        response_failure = (
            workflow_error and not api_failure
        )

        record = {
            "incident": incident,
            "true_label": row["label"],
            "b1_label": b1label,
            "b3_label": b3label,
            "b1_correct": b1label == row["label"],
            "b3_correct": b3label == row["label"],
            "b3_deferred": deferred,
            "api_failure": api_failure,
            "response_failure": response_failure,
            "api_attempts": attempts,
            "api_latency_seconds": latency,
            "retry_recovered": api.get(
                "retry_recovered", False
            ),
            "review_status": result["review_status"],
            "repair_proposal": result["proposal"]["action"],
            "live_data_modified": result["live_data_modified"],
        }

        rows.append(record)

        print(
            f"Actual: {row['label']} | "
            f"B1: {b1label} | "
            f"B3: {b3label} | "
            f"Attempts: {attempts} | "
            f"Latency: {latency}s",
            flush=True,
        )

    n = len(rows)

    b1_correct = sum(r["b1_correct"] for r in rows)
    b3_correct = sum(r["b3_correct"] for r in rows)

    deferrals = sum(r["b3_deferred"] for r in rows)
    api_failures = sum(r["api_failure"] for r in rows)

    response_failures = sum(
        r["response_failure"] for r in rows
    )

    non_deferred = [
        r for r in rows if not r["b3_deferred"]
    ]

    retried = sum(
        r["api_attempts"] > 1 for r in rows
    )

    recovered = sum(
        r["retry_recovered"] for r in rows
    )

    latencies = [
        r["api_latency_seconds"]
        for r in rows
        if r["api_latency_seconds"] is not None
    ]

    metrics = {
        "architecture": "LIGHTGBM_OLLAMA",
        "inference_environment": "LOCAL",
        "model": a.model,
        "split": a.split,
        "total_incidents": n,

        "b1_accuracy": b1_correct / n,
        "b3_accuracy": b3_correct / n,

        "b3_correct_diagnoses": b3_correct,

        "b3_non_deferred_accuracy": (
            sum(r["b3_correct"] for r in non_deferred)
            / len(non_deferred)
            if non_deferred else None
        ),

        "b3_deferrals": deferrals,
        "b3_deferral_rate": deferrals / n,
        "b3_coverage": len(non_deferred) / n,

        "api_failures": api_failures,
        "api_failure_rate": api_failures / n,

        "response_failures": response_failures,
        "response_failure_rate": response_failures / n,

        "successful_diagnosis_response_rate": (
            n - api_failures - response_failures
        ) / n,

        "total_api_attempts": sum(
            r["api_attempts"] for r in rows
        ),

        "retried_incidents": retried,
        "retry_rate": retried / n,

        "recovered_incidents": recovered,
        "retry_recovery_rate": (
            recovered / retried if retried else None
        ),

        "average_latency_seconds": (
            mean(latencies) if latencies else None
        ),

        "median_latency_seconds": (
            median(latencies) if latencies else None
        ),

        "maximum_latency_seconds": (
            max(latencies) if latencies else None
        ),

        "total_latency_seconds": sum(latencies),

        "live_data_modified_count": sum(
            r["live_data_modified"] for r in rows
        ),

        "repair_success_measured": False,
    }

    a.output_dir.mkdir(parents=True, exist_ok=True)

    with (a.output_dir / "comparison.csv").open(
        "x", newline=""
    ) as f:

        writer = csv.DictWriter(
            f, fieldnames=list(rows[0])
        )

        writer.writeheader()
        writer.writerows(rows)

    with (a.output_dir / "metrics.json").open("x") as f:
        json.dump(metrics, f, indent=2)

    print("\n" + "=" * 60)
    print("FINAL B1 VS B3 RESULTS")
    print("=" * 60)

    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{key}: {value:.4f}")
        else:
            print(f"{key}: {value}")

    print("\nResults saved to:", a.output_dir)
    print("Repair success not measured.")
    print("Test split may have been previously inspected.")


if __name__ == "__main__":
    main()
