from unittest.mock import ANY, Mock

import pytest

from mlops.agent import telemetry
from mlops.agent.main import run_agent


@pytest.fixture
def metrics(monkeypatch):
    instruments = {
        "requests_total": Mock(),
        "tool_calls_total": Mock(),
        "llm_duration": Mock(),
        "errors_total": Mock(),
        "steps": Mock(),
    }

    monkeypatch.setattr(
        telemetry,
        "_metrics",
        instruments,
    )

    return instruments


def test_request_counter(metrics):
    with telemetry.operation("request", "run"):
        pass

    metrics["requests_total"].add.assert_called_once_with(
        1,
        {},
    )


def test_tool_counter(metrics):
    with telemetry.operation("tool", "scan_prompt"):
        pass

    metrics["tool_calls_total"].add.assert_called_once_with(
        1,
        {"tool": "scan_prompt"},
    )


def test_llm_duration(metrics):
    with telemetry.operation("llm", "bonsai2-27b"):
        pass

    metrics["llm_duration"].record.assert_called_once_with(
        ANY,
        {"model": "bonsai2-27b"},
    )

    duration = metrics["llm_duration"].record.call_args.args[0]

    assert duration >= 0


def test_error_counter(metrics):
    with pytest.raises(RuntimeError), telemetry.operation("tool", "scan_prompt"):
        raise RuntimeError("Test error")

    metrics["errors_total"].add.assert_called_once_with(
        1,
        {
            "stage": "tool",
            "reason": "execution_failed",
        },
    )


def test_agent_steps(metrics):
    tools = Mock()
    tools.state.return_value = {}
    tools.result_text.return_value = "Проверка ML: не выполнена."

    answer = run_agent(
        "Проверка",
        tools,
        ask=lambda messages: '{"action": "final", "view": "overview"}',
    )

    assert answer == "Проверка ML: не выполнена."
    tools.result_text.assert_called_once_with("overview")

    metrics["steps"].record.assert_called_once_with(
        1,
        {},
    )


def test_telemetry_disabled(monkeypatch):
    monkeypatch.setattr(
        telemetry,
        "_metrics",
        None,
    )

    with telemetry.operation("request", "run"):
        pass

    telemetry.record_metric("steps", 1)
