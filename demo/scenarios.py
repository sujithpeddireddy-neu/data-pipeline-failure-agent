"""Prepared synthetic scenarios for the PipeFail live demo."""

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq


CLEAN_FEATURES = {
    "file_missing": 0,
    "schema_comparison_available": 1,
    "missing_column_count": 0,
    "added_column_count": 0,
    "type_change_count": 0,
    "row_count_available": 1,
    "row_count_change_pct": 0.0,
    "max_null_rate_increase_pp": 0.0,
    "max_null_rate_decrease_pp": 0.0,
    "invalid_rate_available": 1,
    "invalid_distance_increase_pp": 0.0,
    "distance_probe_failed": 0,
    "revenue_probe_failed": 0,
    "arrival_available": 0,
    "late_arrival_minutes": 0.0,
    "late_arrival_flag": 0,
}


SCENARIOS = {
    "f2_success": {
        "title": "F2 - Type mismatch",
        "category": "Successful repair",
        "expected_label": "F2",
        "description": (
            "The total_amount column has changed from "
            "double to string, but its values remain convertible."
        ),
        "source": "Hand-written synthetic Parquet fixture",
        "expected_outcome": (
            "Type conversion, sandbox validation, "
            "and pending human approval."
        ),
    },
    "f3_null_spike": {
        "title": "F3 - Null spike",
        "category": "Manual review",
        "expected_label": "F3",
        "description": (
            "The RatecodeID column experiences a "
            "30 percentage-point increase in null values."
        ),
        "source": "Hand-written synthetic feature scenario",
        "expected_outcome": (
            "Manual review without automatic row quarantine."
        ),
    },
    "f2_unsafe": {
        "title": "F2 - Unsafe type conversion",
        "category": "Operational safeguard",
        "expected_label": "F2",
        "description": (
            "The total_amount column contains a non-numeric "
            "string that cannot be safely converted to double."
        ),
        "source": "Hand-written synthetic Parquet fixture",
        "expected_outcome": (
            "Unsafe conversion blocked or deferred, "
            "with original data preserved."
        ),
    },
}


def prepare_scenario(scenario_id, output_dir):
    """Create isolated inputs for one demo execution."""

    if scenario_id not in SCENARIOS:
        raise ValueError(f"Unknown scenario: {scenario_id}")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    features = CLEAN_FEATURES.copy()

    if scenario_id == "f3_null_spike":

        features["max_null_rate_increase_pp"] = 30.0

        raw_evidence = {
            "column_statistics": {
                "RatecodeID": {
                    "reference_null_rate": 0.172,
                    "candidate_null_rate": 0.472,
                    "null_rate_increase_pp": 30.0,
                }
            },
            "logs": [
                "Unexpected increase in RatecodeID null values.",
                "Reference null rate: 17.2%.",
                "Candidate null rate: 47.2%.",
                "Existing legitimate null values may be present.",
            ],
        }

        return {
            "metadata": SCENARIOS[scenario_id],
            "features": features,
            "raw_evidence": raw_evidence,
            "candidate_path": None,
            "reference_path": None,
        }

    reference = pa.table({
        "trip_distance": pa.array(
            [1.0, 3.5, 2.25],
            type=pa.float64(),
        ),
        "total_amount": pa.array(
            [12.50, 20.25, 16.75],
            type=pa.float64(),
        ),
    })

    if scenario_id == "f2_unsafe":
        candidate_amounts = pa.array(
            ["12.50", "INVALID_AMOUNT", "16.75"],
            type=pa.string(),
        )
    else:
        candidate_amounts = reference["total_amount"].cast(
            pa.string()
        )

    candidate = pa.table({
        "trip_distance": reference["trip_distance"],
        "total_amount": candidate_amounts,
    })

    reference_path = output_dir / "reference.parquet"
    candidate_path = output_dir / "candidate.parquet"

    pq.write_table(reference, reference_path)
    pq.write_table(candidate, candidate_path)

    features["type_change_count"] = 1
    features["revenue_probe_failed"] = 1

    raw_evidence = {
        "reference": {
            "exists": True,
            "row_count": reference.num_rows,
            "schema": {
                field.name: str(field.type)
                for field in reference.schema
            },
        },
        "candidate": {
            "exists": True,
            "row_count": candidate.num_rows,
            "schema": {
                field.name: str(field.type)
                for field in candidate.schema
            },
        },
        "schema_diff": {
            "missing_columns": [],
            "added_columns": [],
            "type_changes": [
                {
                    "column": "total_amount",
                    "reference_type": "double",
                    "candidate_type": "string",
                }
            ],
        },
        "logs": [
            "Schema validation detected a type mismatch.",
            "Column: total_amount.",
            "Expected type: double.",
            "Observed type: string.",
        ],
    }

    return {
        "metadata": SCENARIOS[scenario_id],
        "features": features,
        "raw_evidence": raw_evidence,
        "candidate_path": candidate_path,
        "reference_path": reference_path,
    }
