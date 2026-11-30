import json
import os

import httpx
from opentelemetry.trace import StatusCode

from mlops.agent.llm import MODEL, LLMError, ask_llm
from mlops.agent.prompts import AGENT_PROMPT
from mlops.agent.telemetry import (
    operation,
    record_error,
    record_metric,
    start_telemetry,
    stop_telemetry,
)
from mlops.agent.tools import SecurityTools, ToolError

API_URL = os.getenv(
    "DETECTOR_API_URL",
    "http://localhost:8000",
)

MAX_STEPS = 8


def parse_decision(response: str) -> dict:
    response = response.strip()

    if response.startswith("```") and response.endswith("```"):
        lines = response.splitlines()
        response = "\n".join(lines[1:-1])

    decision = json.loads(response)

    if not isinstance(decision, dict):
        raise ValueError("Expected JSON object")

    if not isinstance(decision.get("action"), str):
        raise ValueError("Expected action string")

    return decision


def run_agent(
    question: str,
    tools: SecurityTools,
    ask=ask_llm,
) -> str:
    available_tools = {
        "scan_prompt": tools.scan_prompt,
        "explain_risk": tools.explain_risk,
        "save_report": tools.save_report,
    }

    history = []
    steps = 0

    with operation("request", "run") as span:
        try:
            for step in range(MAX_STEPS):
                steps = step + 1

                print(f"\n[Agent] Step {steps}")

                context = {
                    "user_request": question,
                    "current_state": tools.state(),
                    "previous_actions": history,
                }

                messages = [
                    {
                        "role": "system",
                        "content": AGENT_PROMPT,
                    },
                    {
                        "role": "user",
                        "content": json.dumps(
                            context,
                            ensure_ascii=False,
                        ),
                    },
                ]

                try:
                    response = ask(messages)

                except LLMError as exc:
                    span.set_status(StatusCode.ERROR)

                    return f"Ошибка LLM: {exc}"

                try:
                    decision = parse_decision(response)

                except (ValueError, TypeError):
                    record_error(
                        "controller",
                        "invalid_json",
                    )

                    history.append(
                        {
                            "error": "Return valid JSON",
                        }
                    )

                    continue

                action = decision["action"]

                if action == "final":
                    answer = decision.get("answer")

                    if not isinstance(answer, str) or not answer.strip():
                        record_error(
                            "controller",
                            "invalid_answer",
                        )

                        history.append(
                            {
                                "error": "Final answer must be a non-empty string",
                            }
                        )

                        continue

                    return answer

                if action not in available_tools:
                    record_error(
                        "controller",
                        "unknown_tool",
                    )

                    history.append(
                        {
                            "error": "Unknown tool",
                        }
                    )

                    continue

                if any(item.get("action") == action for item in history):
                    record_error(
                        "controller",
                        "repeated_tool",
                    )

                    history.append(
                        {
                            "error": "Tool already executed",
                        }
                    )

                    continue

                print(f"[Agent] Calling tool: {action}")

                try:
                    with operation("tool", action):
                        result = available_tools[action]()

                except (ToolError, LLMError) as exc:
                    span.set_status(StatusCode.ERROR)

                    return f"Не удалось выполнить действие: {exc}"

                print(f"[Tool result] {result}")

                history.append(
                    {
                        "action": action,
                        "result": result,
                    }
                )

            record_error(
                "controller",
                "max_steps_reached",
            )

            span.set_status(StatusCode.ERROR)

            return "Достигнут лимит шагов агента."

        finally:
            record_metric("steps", steps)

            span.set_attribute(
                "agent.steps",
                steps,
            )


def show_results(tools: SecurityTools):
    if tools.scan_result is not None:
        print("\nРезультат ML-модели")

        print(
            json.dumps(
                tools.scan_result,
                ensure_ascii=False,
                indent=2,
            )
        )

    if tools.explanation is not None:
        print("\nАнализ LLM")
        print(
            json.dumps(
                tools.explanation.model_dump(mode="json"),
                ensure_ascii=False,
                indent=2,
            )
        )

    if tools.report_path is not None:
        print("\nСохранённый отчёт")
        print(tools.report_path)


def main():
    print("=" * 50)
    print("Security Analysis Agent")
    print(f"LLM: {MODEL}")
    print(f"Detector API: {API_URL}")
    print("=" * 50)

    if not os.getenv("FTII_API_KEY"):
        print("Не задана переменная FTII_API_KEY")
        return

    print("\nКоманды:")
    print("/new  — проверить новый промпт")
    print("/exit — завершить работу")
    print("\nИспользуйте тестовые тексты без секретов.")

    with httpx.Client(base_url=API_URL) as client:
        tools = None

        while True:
            try:
                if tools is None:
                    candidate = input("\nВведите промпт для проверки: ")

                    if candidate.strip() == "/exit":
                        break

                    tools = SecurityTools(
                        candidate=candidate,
                        client=client,
                    )

                question = input("\nВы (команда агенту): ").strip()

                if question == "/exit":
                    break

                if question == "/new":
                    tools = None
                    continue

                if not question:
                    continue

                answer = run_agent(question, tools)

                print(f"\nАгент: {answer}")

                show_results(tools)

            except (KeyboardInterrupt, EOFError):
                print("\nЗавершение работы")
                break

            except ValueError as exc:
                print(f"\nОшибка: {exc}")

            except Exception as exc:
                print(f"\nОшибка выполнения: {type(exc).__name__}")


if __name__ == "__main__":
    start_telemetry()

    try:
        main()
    finally:
        stop_telemetry()
