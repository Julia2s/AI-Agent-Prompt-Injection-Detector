import os

from openai import OpenAI, OpenAIError

from mlops.agent.telemetry import operation

BASE_URL = "https://ftii.llm.actcognitive.org/v1"
MODEL = "bonsai2-27b"


class LLMError(Exception):
    """LLM request execution error."""


def ask_llm(messages: list[dict]) -> str:
    with operation("llm", MODEL):
        try:
            with OpenAI(
                base_url=BASE_URL,
                api_key=os.environ["FTII_API_KEY"],
                timeout=60.0,
                max_retries=1,
            ) as client:
                response = client.chat.completions.create(
                    model=MODEL,
                    messages=messages,
                )

            content = response.choices[0].message.content

        except (OpenAIError, KeyError, IndexError) as exc:
            raise LLMError("Не удалось получить ответ от LLM API") from exc

        if not content or not content.strip():
            raise LLMError("LLM вернула пустой ответ")

        return content
