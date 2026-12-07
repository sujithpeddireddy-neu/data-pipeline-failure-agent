# B3: LightGBM + Local Qwen via Ollama

## Overview

B3 integrates a frozen LightGBM classifier with a locally hosted
Qwen2.5:7B language model through Ollama and LangGraph.

LightGBM produces an initial failure classification. Qwen examines
that prediction alongside structured pipeline features and available
evidence, then returns a structured diagnosis.

The deterministic repair layer retains authority over repair proposals.
The LLM cannot directly authorize or execute changes to live data.

## Architecture

1. LightGBM predicts the failure class.
2. LangGraph sends the prediction and structured evidence to Ollama.
3. Qwen2.5:7B returns a JSON diagnosis.
4. JSON Schema validation checks the response.
5. Existing deterministic runbook logic determines permitted actions.
6. Eligible repairs may be tested in an isolated sandbox.
7. Human approval remains required.

Failure classes: CLEAN, F1, F2, F3, F4, F5, F6.

## Local environment

Tested on:
- Apple Silicon MacBook Air, 16 GB unified memory
- Python 3.11.18
- Ollama with Qwen2.5:7B
- LangGraph 1.2.24
- Requests 2.34.2
- JSON Schema 4.26.0

Install project dependencies:

    python -m pip install -e ".[dev,ml]"
    python -m pip install -r requirements-ollama.txt

Install Ollama separately and download the model:

    ollama pull qwen2.5:7b

Ensure the Ollama server is running locally on port 11434.

## Smoke evaluation

    python scripts/evaluate_ollama_repairs.py \
      --model-dir results/smoke_runs/<run-id>/lightgbm \
      --data-dir tests/fixtures/smoke_test \
      --split val \
      --limit 14 \
      --output-dir results/ollama_validation

Results:
- 14/14 diagnoses correct
- 0 deferrals
- 0 inference failures
- Mean inference latency: 7.52 seconds

## Full benchmark

Dataset: synthetic NYC TLC-based pipeline failure benchmark.

Splits:
- Training: 600 incidents
- Validation: 200 incidents
- Testing: 400 incidents

The frozen LightGBM model was loaded from:

    docs/experiments/walkthrough_v1/lightgbm

Benchmark inputs were retrieved using DVC and verified against the
frozen model manifest's dataset hashes.

### Full validation

- B1 LightGBM accuracy: 200/200 (100%)
- B3 LightGBM + Qwen accuracy: 200/200 (100%)
- B3 deferrals: 0
- Mean B3 inference latency: 11.27 seconds

### Full testing

- B1 LightGBM accuracy: 400/400 (100%)
- B3 LightGBM + Qwen accuracy: 400/400 (100%)
- B3 deferrals: 0
- No incorrect LightGBM overrides
- No external LLM API calls
- No live data modifications

### Feature overlap analysis

Of the 400 test incidents:
- 275 had exact feature vectors appearing in training.
- 125 had feature vectors not appearing in training.

B3 correctly diagnosed all 275 seen and all 125 unseen feature
vectors. Unseen vectors occurred only in F3, F4 and F5.

These findings do not establish generalization to unseen patterns
across all failure classes.

## Real local LLM sandbox demonstration

A controlled F2 type-mismatch example was evaluated using a real
local Qwen inference call.

Observed:
- LightGBM diagnosis: F2
- Qwen diagnosis: F2
- Proposed action: CONVERT_TYPE
- Proposal status: SANDBOX_ELIGIBLE
- Sandbox execution: SUCCEEDED
- Sandbox validation: PASSED
- Human review: still required
- Original candidate and reference files: unchanged

This is a single verified integration example, not an aggregate
repair success benchmark.

## Software tests

    python -m pytest -q

Observed result: 106 passed.

Tests cover structured responses, validation failures, retries,
timeouts, safe fallback, action restrictions, audit integrity,
human approval and other existing project functionality.

## Safety and limitations

- The benchmark is synthetic, not a live production dataset.
- Some test feature vectors overlap exactly with training.
- The test split was inspected during prior development.
- B3 did not improve full benchmark accuracy over B1.
- Real-world generalization has not been established.
- Aggregate repair correctness has not been measured.
- No live production repairs were performed.
- The workflow requires human approval for repair proposals.
- The evidence allowlist limits top-level fields but does not
  guarantee that sensitive content inside logs is removed.
- The current local agent reuses the shared prompt definition
  from gemini_agent.py.

## Conclusion

B3 demonstrated reliable local structured diagnosis on the
available synthetic benchmark, without reliance on an external
LLM inference service.

Its main demonstrated benefit is a locally deployable reasoning
and recommendation layer while preserving deterministic repair
safeguards and human oversight. It did not demonstrate an accuracy
improvement over the frozen LightGBM baseline.
