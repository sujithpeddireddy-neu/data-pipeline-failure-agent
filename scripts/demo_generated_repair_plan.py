"""Experimental B3 plan generator: LLM chooses a PARAMETERIZED plan, safeguards decide execution.

Run from the PipeFail repository root:
  python scripts/demo_generated_repair_plan.py --scenario f2_success
  python scripts/demo_generated_repair_plan.py --scenario f2_unsafe
  python scripts/demo_generated_repair_plan.py --scenario f3_null_spike

Does NOT modify production inputs, original workflow, or trained model.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import tempfile
import time
import sys

# Support `python scripts/demo_generated_repair_plan.py` from the repository root.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import requests
from jsonschema import validate

from pipefail.contracts.schemas import DiagnosisResult, FailureType, RepairAction
from pipefail.diagnosis.lightgbm_runbook import LightGBMRunbook
from pipefail.repair.actions import RepairProposal, propose_repair
from pipefail.repair.sandbox import execute_in_sandbox
from pipefail.repair.validator import validate_sandbox

MODEL_DIR = ROOT / "docs/experiments/walkthrough_v1/lightgbm"
OUTPUT_DIR = ROOT / "results/llm_generated_plan"

# Ollama generates a plan, not arbitrary Python/SQL. The action vocabulary is
# broad enough to see unsafe ideas, but ONLY CONVERT_TYPE can reach the sandbox.
from pipefail.repair.generated_plan import (
    PLAN_SCHEMA,
    SYSTEM_PROMPT,
    _hash,
    _trusted_restoration_orientation,
    propose_with_qwen,
    authorize_plan,
    generate_checked_plan,
)


def run(scenario_id: str, model: str, timeout: int) -> dict:
    from demo.scenarios import prepare_scenario

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix=f"{scenario_id}_", dir=OUTPUT_DIR))
    case = prepare_scenario(scenario_id, run_dir)
    from pipefail.workflows.generated_plan_workflow import (
        run_generated_plan_workflow,
    )

    classifier = LightGBMRunbook(
        MODEL_DIR / "model.txt",
        MODEL_DIR / "run_manifest.json",
    )

    return run_generated_plan_workflow(
        recommender=classifier,
        case=case,
        scenario_id=scenario_id,
        run_dir=run_dir,
        model=model,
        timeout=timeout,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=("f2_success", "f2_unsafe", "f3_null_spike"), default="f2_success")
    parser.add_argument("--model", default="qwen2.5:7b")
    parser.add_argument("--timeout", type=int, default=120)
    args = parser.parse_args()
    print(json.dumps(run(args.scenario, args.model, args.timeout), indent=2, default=str))


if __name__ == "__main__":
    main()
