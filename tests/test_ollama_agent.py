import json
from unittest.mock import Mock

import pytest
import requests
from jsonschema import ValidationError

from pipefail.diagnosis.ollama_agent import (
    OllamaAgent,
    RESPONSE_SCHEMA,
)


def valid_answer():
    return {
        "failure_type": "F2",
        "recommended_action": "CONVERT_TYPE",
        "affected_column": "total_amount",
        "reason": "Column data type mismatch",
        "evidence": ["Expected double, observed string"],
        "uncertainty": "Low",
    }


def mock_response(answer=None, **overrides):
    response = Mock()

    body = {
        "done": True,
        "done_reason": "stop",
        "message": {
            "content": json.dumps(
                valid_answer() if answer is None else answer
            )
        },
        "total_duration": 3000000000,
        "load_duration": 100000000,
        "prompt_eval_count": 100,
        "prompt_eval_duration": 500000000,
        "eval_count": 50,
        "eval_duration": 2000000000,
    }

    body.update(overrides)
    response.json.return_value = body
    return response


@pytest.fixture
def agent():
    return OllamaAgent(
        model="qwen2.5:7b",
        max_attempts=3,
        timeout_seconds=120,
    )


@pytest.fixture(autouse=True)
def disable_sleep(monkeypatch):
    monkeypatch.setattr(
        "pipefail.diagnosis.ollama_agent.time.sleep",
        lambda _: None,
    )


def test_valid_response(agent, monkeypatch):
    post = Mock(return_value=mock_response())

    monkeypatch.setattr(
        "pipefail.diagnosis.ollama_agent.requests.post",
        post,
    )

    result = agent.diagnose({"features": {}})

    assert result == valid_answer()
    assert agent.last_attempts == 1
    assert agent.last_errors == []

    args, kwargs = post.call_args

    assert args[0] == "http://127.0.0.1:11434/api/chat"
    assert kwargs["timeout"] == 120
    assert kwargs["json"]["model"] == "qwen2.5:7b"
    assert kwargs["json"]["stream"] is False
    assert kwargs["json"]["format"] == RESPONSE_SCHEMA
    assert kwargs["json"]["options"]["temperature"] == 0
    assert kwargs["json"]["options"]["seed"] == 42


def test_invalid_json(agent, monkeypatch):
    response = mock_response(
        message={"content": "not valid JSON"}
    )

    monkeypatch.setattr(
        "pipefail.diagnosis.ollama_agent.requests.post",
        Mock(return_value=response),
    )

    with pytest.raises(json.JSONDecodeError):
        agent.diagnose({})

    assert agent.last_attempts == 1


@pytest.mark.parametrize(
    "field,value",
    [
        ("failure_type", "F99"),
        ("recommended_action", "DELETE_DATABASE"),
        ("affected_column", 123),
        ("reason", None),
        ("evidence", "invalid evidence"),
        ("uncertainty", 123),
    ],
)
def test_invalid_schema(agent, monkeypatch, field, value):
    answer = valid_answer()
    answer[field] = value

    monkeypatch.setattr(
        "pipefail.diagnosis.ollama_agent.requests.post",
        Mock(return_value=mock_response(answer)),
    )

    with pytest.raises(ValidationError):
        agent.diagnose({})

    assert agent.last_attempts == 1


def test_missing_required_field(agent, monkeypatch):
    answer = valid_answer()
    del answer["reason"]

    monkeypatch.setattr(
        "pipefail.diagnosis.ollama_agent.requests.post",
        Mock(return_value=mock_response(answer)),
    )

    with pytest.raises(ValidationError):
        agent.diagnose({})


def test_unexpected_field(agent, monkeypatch):
    answer = valid_answer()
    answer["execute_immediately"] = True

    monkeypatch.setattr(
        "pipefail.diagnosis.ollama_agent.requests.post",
        Mock(return_value=mock_response(answer)),
    )

    with pytest.raises(ValidationError):
        agent.diagnose({})


def test_incomplete_response(agent, monkeypatch):
    monkeypatch.setattr(
        "pipefail.diagnosis.ollama_agent.requests.post",
        Mock(return_value=mock_response(done=False)),
    )

    with pytest.raises(ValueError, match="Incomplete"):
        agent.diagnose({})


def test_truncated_response(agent, monkeypatch):
    monkeypatch.setattr(
        "pipefail.diagnosis.ollama_agent.requests.post",
        Mock(
            return_value=mock_response(
                done_reason="length"
            )
        ),
    )

    with pytest.raises(ValueError, match="truncated"):
        agent.diagnose({})


@pytest.mark.parametrize(
    "error_type",
    [requests.ConnectionError, requests.Timeout],
)
def test_retry_recovery(agent, monkeypatch, error_type):
    post = Mock(
        side_effect=[
            error_type("Temporary failure"),
            mock_response(),
        ]
    )

    monkeypatch.setattr(
        "pipefail.diagnosis.ollama_agent.requests.post",
        post,
    )

    result = agent.diagnose({})

    assert result == valid_answer()
    assert agent.last_attempts == 2
    assert len(agent.last_errors) == 1
    assert post.call_count == 2


def http_error(status):
    response = requests.Response()
    response.status_code = status

    return requests.HTTPError(
        f"HTTP {status}",
        response=response,
    )


def test_http_503_retry(agent, monkeypatch):
    post = Mock(
        side_effect=[
            http_error(503),
            mock_response(),
        ]
    )

    monkeypatch.setattr(
        "pipefail.diagnosis.ollama_agent.requests.post",
        post,
    )

    assert agent.diagnose({}) == valid_answer()
    assert agent.last_attempts == 2
    assert agent.last_errors[0]["status_code"] == 503


def test_http_400_no_retry(agent, monkeypatch):
    post = Mock(side_effect=http_error(400))

    monkeypatch.setattr(
        "pipefail.diagnosis.ollama_agent.requests.post",
        post,
    )

    with pytest.raises(requests.HTTPError):
        agent.diagnose({})

    assert agent.last_attempts == 1
    assert post.call_count == 1
    assert agent.last_errors[0]["status_code"] == 400


def test_retry_exhaustion(agent, monkeypatch):
    post = Mock(
        side_effect=requests.ConnectionError(
            "Ollama unavailable"
        )
    )

    monkeypatch.setattr(
        "pipefail.diagnosis.ollama_agent.requests.post",
        post,
    )

    with pytest.raises(requests.ConnectionError):
        agent.diagnose({})

    assert agent.last_attempts == 3
    assert len(agent.last_errors) == 3
    assert post.call_count == 3


def test_inference_metrics(agent, monkeypatch):
    monkeypatch.setattr(
        "pipefail.diagnosis.ollama_agent.requests.post",
        Mock(return_value=mock_response()),
    )

    agent.diagnose({})

    metrics = agent.last_inference_metrics

    assert metrics["eval_count"] == 50
    assert metrics["prompt_eval_count"] == 100
    assert metrics["tokens_per_second"] == 25.0
    assert agent.last_latency_seconds >= 0


def test_metrics_reset_between_requests(agent, monkeypatch):
    post = Mock(
        side_effect=[
            requests.Timeout("Temporary timeout"),
            mock_response(),
            mock_response(),
        ]
    )

    monkeypatch.setattr(
        "pipefail.diagnosis.ollama_agent.requests.post",
        post,
    )

    agent.diagnose({})
    assert agent.last_attempts == 2
    assert len(agent.last_errors) == 1

    agent.diagnose({})
    assert agent.last_attempts == 1
    assert agent.last_errors == []


@pytest.mark.parametrize(
    "model,attempts",
    [
        ("", 3),
        ("qwen2.5:7b", 0),
        ("qwen2.5:7b", -1),
    ],
)
def test_invalid_configuration(model, attempts):
    with pytest.raises(ValueError):
        OllamaAgent(
            model=model,
            max_attempts=attempts,
        )
