"""Local structured LLM reasoning through Ollama."""

import json
import time
import requests

from pipefail.contracts.schemas import FailureType, RepairAction
from pipefail.diagnosis.gemini_agent import PROMPT


RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "failure_type": {
            "type": "string",
            "enum": [x.value for x in FailureType],
        },
        "recommended_action": {
            "type": "string",
            "enum": [x.value for x in RepairAction],
        },
        "affected_column": {
            "type": ["string", "null"],
        },
        "reason": {"type": "string"},
        "evidence": {
            "type": "array",
            "items": {"type": "string"},
        },
        "uncertainty": {"type": "string"},
    },
    "required": [
        "failure_type",
        "recommended_action",
        "affected_column",
        "reason",
        "evidence",
        "uncertainty",
    ],
    "additionalProperties": False,
}


class OllamaAgent:

    def __init__(
        self,
        model="qwen2.5:7b",
        max_attempts=3,
        timeout_seconds=120,
    ):
        if not model or max_attempts < 1:
            raise ValueError("Invalid model or attempt count")

        self.model = model
        self.max_attempts = max_attempts
        self.timeout_seconds = timeout_seconds

        self.last_attempts = 0
        self.last_latency_seconds = 0.0
        self.last_errors = []
        self.last_inference_metrics = {}

    def diagnose(self, payload):

        self.last_attempts = 0
        self.last_latency_seconds = 0.0
        self.last_errors = []
        self.last_inference_metrics = {}

        start = time.monotonic()

        request_body = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": PROMPT + " Allowed actions: "
                    + ", ".join(x.value for x in RepairAction),
                },
                {
                    "role": "user",
                    "content": json.dumps(payload, default=str),
                },
            ],
            "stream": False,
            "format": RESPONSE_SCHEMA,
            "keep_alive": "30m",
            "options": {
                "temperature": 0,
                "seed": 42,
                "num_ctx": 8192,
                "num_predict": 1024,
            },
        }

        try:
            for attempt in range(1, self.max_attempts + 1):

                self.last_attempts = attempt

                print(
                    f"[Ollama] {self.model} | "
                    f"Attempt {attempt}/{self.max_attempts}",
                    flush=True,
                )

                try:
                    response = requests.post(
                        "http://127.0.0.1:11434/api/chat",
                        json=request_body,
                        timeout=self.timeout_seconds,
                    )

                    response.raise_for_status()

                except requests.RequestException as exc:

                    status = (
                        exc.response.status_code
                        if exc.response is not None
                        else None
                    )

                    self.last_errors.append({
                        "attempt": attempt,
                        "error_type": type(exc).__name__,
                        "status_code": status,
                    })

                    retryable = (
                        isinstance(
                            exc,
                            (requests.Timeout,
                             requests.ConnectionError),
                        )
                        or status in (408, 429, 500, 502, 503, 504)
                    )

                    if not retryable or attempt == self.max_attempts:
                        raise

                    time.sleep(2 ** attempt)
                    continue

                result = response.json()

                if not result.get("done"):
                    raise ValueError("Incomplete Ollama response")

                if result.get("done_reason") == "length":
                    raise ValueError("Ollama response truncated")

                answer = json.loads(
                    result["message"]["content"]
                )

                from jsonschema import validate
                validate(answer, RESPONSE_SCHEMA)

                self.last_inference_metrics = {
                    key: result.get(key)
                    for key in (
                        "total_duration",
                        "load_duration",
                        "prompt_eval_count",
                        "prompt_eval_duration",
                        "eval_count",
                        "eval_duration",
                    )
                }

                duration = result.get("eval_duration", 0) or 0

                self.last_inference_metrics["tokens_per_second"] = (
                    result.get("eval_count", 0) / (duration / 1e9)
                    if duration > 0 else None
                )

                print(
                    f"[Ollama] Diagnosis: "
                    f"{answer['failure_type']}",
                    flush=True,
                )

                return answer

        finally:
            self.last_latency_seconds = round(
                time.monotonic() - start, 3
            )

            print(
                f"[Ollama] Latency: "
                f"{self.last_latency_seconds}s",
                flush=True,
            )
