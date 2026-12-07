# PipeFail — Interactive Streamlit Dashboard

Northeastern University | CS 6170 Capstone

## Overview

The PipeFail dashboard provides an interactive interface for
data pipeline failure diagnosis, repair recommendations,
sandbox execution, validation, human review and audit logging.

The dashboard uses the existing PipeFail backend and frozen
LightGBM model. No additional model training is required.

## Supported architectures

| Architecture | Dashboard support |
|---|---|
| B0 - Rule-based | Live execution |
| B1 - LightGBM + Runbook | Live execution |
| B2 - LightGBM + Gemini | Recorded benchmark results only |
| B3 - LightGBM + Local Qwen | Live execution through Ollama |

Gemini API access is not required to run the dashboard.

## Installation

Clone the repository and navigate to its root directory.

Create a Python environment:

```bash
conda create -n pipefail python=3.11 -y
conda activate pipefail
```

Install the project and dashboard dependencies:

```bash
python -m pip install -e ".[dev,ml]"
python -m pip install -r requirements-ollama.txt
python -m pip install -r requirements-demo.txt
```

## Local LLM setup

Install Ollama from https://ollama.com/download.

On macOS with Homebrew:

```bash
brew install ollama
brew services start ollama
```

Download the local model:

```bash
ollama pull qwen2.5:7b
```

Verify model availability:

```bash
ollama list
curl -s http://127.0.0.1:11434/api/tags
```

The default local model is qwen2.5:7b.

The model can be configured through the OLLAMA_MODEL
environment variable.

## Launch the dashboard

From the repository root:

```bash
python -m streamlit run demo/app.py
```

Open http://localhost:8501 in a browser.

The Streamlit server is configured to bind to localhost,
and usage telemetry is disabled.

## Dashboard features

### Live Diagnosis

- Architecture and incident selection
- Live failure classification
- Expected and predicted failure labels
- Incident evidence and schema changes
- Execution latency
- LLM reasoning where applicable

### Repair and Validation

- Suggested and enforced repair actions
- Deterministic safety interventions
- Isolated sandbox execution
- Validation against a clean reference
- Before-and-after data previews
- Schema restoration checks
- Original-file integrity checks
- Downloadable sandbox trial output

### Human Review

- Approve validated sandbox repairs
- Reject repair proposals
- Escalate incidents for investigation
- Record reviewer notes and timestamps
- Download separate review audit records

Approval is available only when sandbox execution,
validation and original-file integrity checks pass.

Review decisions do not deploy production changes.

### Model Comparison

Previously recorded benchmark results are displayed for
smoke validation, full validation and full test datasets.

B2 Gemini results are historical only.

The dashboard reports diagnosis accuracy, coverage,
deferrals, latency and benchmark limitations where available.

### Audit Logs

Each execution produces isolated audit records under:

    results/streamlit_demo/

Human-review decisions are stored separately as
human_review.json files.

Generated results are excluded from version control.

## Suggested demonstration scenarios

### Successful F2 type mismatch

The total_amount column changes from double to string,
while its values remain convertible.

Expected behavior:

- Diagnose F2
- Propose type restoration
- Execute the repair in an isolated sandbox
- Validate against the clean reference
- Preserve original files
- Allow human review

### F3 null spike

The RatecodeID column experiences an increase in null values.

Expected behavior:

- Diagnose F3
- Enforce manual review
- Prevent unverified data-changing repairs
- Allow rejection or escalation

The exact LLM recommendation may vary between runs.

### Unsafe F2 type conversion

The total_amount column contains a non-numeric string.

Expected behavior:

- Diagnose F2
- Block the unsuccessful sandbox conversion
- Prevent approval
- Preserve the original files
- Allow rejection or escalation

These dashboard scenarios use hand-written synthetic
demonstration inputs and are not independent test cases.

## Testing

```bash
python -m pytest -q
python -m compileall -q demo/
python -m pip check
```

During dashboard development, all 106 existing regression
tests passed.

The successful repair, unsafe conversion, manual-review
fallback, repaired data preview and review decisions were
also manually tested through the dashboard.

## Limitations

- Research prototype, not a production deployment system.
- Synthetic benchmark data with training/test feature overlap.
- Diagnosis accuracy does not establish repair correctness.
- Aggregate repair success has not been measured.
- Local LLM responses may vary.
- Human review is a demonstration-level interface,
  not an authenticated production approval system.
- No autonomous production repairs are supported.
