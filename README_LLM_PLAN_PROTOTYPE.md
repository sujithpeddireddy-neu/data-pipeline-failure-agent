# PipeFail: Experimental Qwen-generated repair plans

## Purpose

This is a **non-disruptive prototype**, not a replacement for B3 or a production repair engine.

It asks the locally running Qwen model for a structured plan (`action`, `column`, `source_type`, `target_type`, `reason`, `preconditions`) instead of simply mapping the diagnosed failure to a fixed repair. It validates the plan against **independent reference/candidate schema evidence** and the existing `propose_repair` safety gate. Only an eligible `CONVERT_TYPE` plan can reach the existing isolated Parquet sandbox. A bad proposal, invalid conversion, absent clean reference, mismatched type, or other action is blocked or deferred. Even a validated repair remains pending human approval; there is **no deployment or live data modification**.

**F3 no-invented-types guard (v4):** Live Qwen testing with v3 produced the correct F3 `MANUAL_REVIEW` action, but improperly supplied `source_type=float`, `target_type=float` without schema evidence. The independent gate now DENIES any `MANUAL_REVIEW` with non-null source/target types, giving Qwen one corrective retry and preserving both attempts. An uncorrected output stays blocked. This is a metadata grounding improvement, not a change to executable operations. Verify locally with real Ollama before pushing.

**F2 direction correction (v3):** Live Qwen testing exposed a regression: after improving F3 handling, Qwen reversed F2 repair direction (`double -> string` instead of candidate `string -> reference double`) and subsequently deferred both F2 fixtures. This version clarifies that a *repair* goes from **CURRENT candidate type -> desired reference type**, provides a read-only orientation derived from independently supplied schema evidence, and gives actionable feedback on mismatched source/target types during the single existing corrective retry. It also explains that F2 does not require a null-rate spike. The deterministic gate, sandbox, and validation remain unchanged. This is a prompt/evidence-grounding fix, not a guarantee that local Qwen will comply on every run; verify on the same three real Qwen fixtures before committing.

**F3 grounding improvement (v2):** the Qwen prompt now explicitly separates null spikes from schema type changes, highlights observed type-change and null-rate evidence, and requires the model to abstain (`MANUAL_REVIEW`) when no supported repair can be justified. If it still proposes an unsupported repair, the system gives it **one corrective retry** with the independent gate's rejection reason. The initial and revised suggestions are both saved under `llm_attempts`. A second unsafe suggestion stays blocked; it is never quietly replaced with a fabricated success. This does not guarantee correct LLM reasoning; inspect the actual Qwen run output.

This demonstrates parameterized LLM plan generation plus deterministic guardrails. It does **not** demonstrate arbitrary or novel code/SQL generation, additional runnable repair classes, or benchmark-wide effectiveness.

## Add to your existing repo (Windows PowerShell)

1. Open `C:\Capstone\CS-6170` and activate your existing `pipefail-integrated` Conda environment.
2. Create an experimental Git branch before changing files:

   ```powershell
   git switch -c experiment/llm-generated-repair-plan
   ```

3. Download the ZIP, then extract its `scripts/` and `tests/` into the root of `C:\Capstone\CS-6170`. Do not overwrite unrelated files.
4. Ensure the Windows model LF fix has been retained:

   ```powershell
   python -c "import lightgbm as lgb; m=lgb.Booster(model_file='docs/experiments/walkthrough_v1/lightgbm/model.txt'); print('Model trees:',m.num_trees())"
   ```

5. Make sure Ollama is running and `qwen2.5:7b` is installed. Execute the tests:

   ```powershell
   python -m pytest -q
   ```

6. Run the real Qwen-generated plan on the successful F2 fixture:

   ```powershell
   python scripts/demo_generated_repair_plan.py --scenario f2_success
   ```

   Look for `llm_generated_plan` (the **model's** proposed parameters), `gate_decision`, `sandbox.status`, `validation.status`, and `outcome`. A successful validation is still `PENDING_HUMAN_REVIEW`.

7. Exercise two safety checks:

   ```powershell
   python scripts/demo_generated_repair_plan.py --scenario f2_unsafe
   python scripts/demo_generated_repair_plan.py --scenario f3_null_spike
   ```

   The unsafe F2 conversion should fail sandbox execution or be deferred. F3 must not result in an executable quarantine, even if the LLM suggests one.

Every execution saves an audit under `results/llm_generated_plan/`. This directory should remain Git-ignored as generated experiment output.

## What to verify before making a commit

- Existing 106 tests still pass; the **fifteen** prototype guardrail tests also pass (expect 121 total if no other tests changed).
- F2 success: model generated the correct exact plan; independent safety gate accepted; sandbox and validation passed.
- F2 unsafe: blocked due to failed conversion or safely deferred.
- F3: expect a `MANUAL_REVIEW` Qwen plan with `source_type` and `target_type` null; any unsupported first attempt appears in `llm_attempts` and may trigger one corrective retry. A wrong second attempt stays `DENIED` with no sandbox operation.
- Input hashes unchanged, no production deployment.
- The existing Streamlit dashboard and B3 workflow remain unchanged.

Stage **only** the two new Python files and this README, not generated data. This is a separate experiment; do not label it the Week 13 demo implementation or move `week13-demo` until the team decides to include it and all checks pass.

## Known limitations

- This is a standalone command-line prototype, not a Streamlit dashboard integration.
- Only the preexisting F2 `CONVERT_TYPE` sandbox operation can execute.
- LightGBM's predicted class is required to agree with F2; LLM suggestions do not override it for repair execution.
- A generated plan that disagrees with independent evidence is denied, even if a human might reasonably find an alternative.
- The test fixtures are synthetic and are not a representative repair benchmark.

## Streamlit Integration

The experimental generated repair-plan workflow is now integrated
into the Streamlit dashboard.

### Shared implementation

- `src/pipefail/repair/generated_plan.py`: structured Qwen plan
  generation, independent authorization and corrective retries.
- `src/pipefail/workflows/generated_plan_workflow.py`: shared
  execution, sandbox validation, integrity checks and audit logging.
- `demo/generated_plan_adapter.py`: dashboard audit adapter.
- `demo/backend.py`: selected incident execution.
- `demo/app.py`: generated plan visualization, safety decisions,
  sandbox results and human review.

Both the CLI and Streamlit use the same shared workflow.

### Launch the dashboard

From the repository root, with the pipefail environment activated
and Ollama running:

    ollama pull qwen2.5:7b
    python -m streamlit run demo/app.py

Select B3 - LightGBM + Qwen Generated Repair Plan.

### Verified scenarios

| Scenario | Generated action | Safety outcome |
|---|---|---|
| F2 valid conversion | CONVERT_TYPE | Sandbox succeeded, validation passed |
| F2 invalid conversion | CONVERT_TYPE | Sandbox failed, approval blocked |
| F3 null spike | MANUAL_REVIEW | Safe deferral, approval blocked |

The dashboard displays:

- LightGBM classification and uncalibrated model score.
- Qwen-generated action, column, source and target types.
- Contextual reasoning and proposed preconditions.
- Independent safety-gate decisions.
- Rejected plans and corrective retry history.
- Sandbox execution and clean-reference validation.
- Before-and-after data and schema comparison.
- Original file integrity checks.
- Human review and downloadable audit records.

### Safety guarantees and limitations

- Only independently authorized F2 type restoration is executable.
- Arbitrary LLM-generated code and SQL are not executed.
- Unsupported plans receive at most one corrective retry.
- Failed corrective requests preserve earlier rejected plans.
- Human approval requires successful sandbox execution,
  validation and unchanged original files.
- Human review records demonstration decisions only.
- No production deployment is performed.

### Testing

The complete regression suite contains 126 passing tests,
including 17 generated-plan safety tests and 3 dashboard
integration tests.

The integration tests mock Qwen responses while exercising
the actual LightGBM model, authorization, sandbox and validator.

All three supported scenarios were also tested manually through
the live Streamlit dashboard with local Qwen inference.

Corrective retry and API failure handling were verified through
automated tests.

### Benchmark interpretation

The historical B3 benchmark evaluates the original LightGBM
and Qwen diagnosis architecture, not this experimental
generated repair-plan workflow.

The new workflow has been tested on controlled synthetic
demonstration scenarios and has not undergone full benchmark
evaluation.

