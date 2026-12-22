import json
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

import httpx

from mlops.agent.llm import MODEL, ask_llm
from mlops.agent.prompts import ANALYSIS_PROMPT
from mlops.agent.rag import (
    KnowledgeBase,
    KnowledgeBaseError,
    RetrievalResult,
    get_knowledge_base,
)
from mlops.agent.schemas import RESULT_VIEWS, SecurityAnalysis, parse_analysis
from mlops.agent.telemetry import operation, record_error, trace_headers

REPORTS_DIR = Path(__file__).resolve().parents[2] / "reports" / "security"


class ToolError(Exception):
    """Security agent tool execution error."""


class SecurityTools:
    def __init__(
        self,
        candidate: str,
        client: httpx.Client,
        reports_dir: Path = REPORTS_DIR,
        confirm=input,
        knowledge_base: KnowledgeBase | None = None,
    ):
        if not candidate.strip():
            raise ValueError("Промпт не должен быть пустым")

        if len(candidate) > 10000:
            raise ValueError("Промпт слишком длинный")

        self.candidate = candidate
        self.client = client
        self.reports_dir = reports_dir
        self.confirm = confirm
        self.knowledge_base = knowledge_base
        self.retrieval: RetrievalResult | None = None

        self.task_id = None
        self.scan_result = None
        self.report_path = None
        self.explanation: SecurityAnalysis | None = None

    def scan_prompt(self) -> dict:
        """Classify text using the existing detector API."""

        if self.scan_result is not None:
            return self.scan_result

        try:
            if self.task_id is None:
                response = self.client.post(
                    "/api/v1/tasks",
                    json={"text": self.candidate},
                    headers=trace_headers(),
                    timeout=5.0,
                )

                if response.status_code == 503:
                    raise ToolError("API перегружен. Повторите запрос позже.")

                response.raise_for_status()
                result = response.json()

                self.task_id = str(uuid.UUID(result["task_id"]))

            else:
                response = self.client.get(
                    f"/api/v1/tasks/{self.task_id}",
                    headers=trace_headers(),
                    timeout=5.0,
                )
                response.raise_for_status()
                result = response.json()

            deadline = time.monotonic() + 30

            while result.get("status") == "PENDING":
                if time.monotonic() >= deadline:
                    raise ToolError(
                        f"Истекло время ожидания задачи. Task ID: {self.task_id}"
                    )

                time.sleep(0.5)

                response = self.client.get(
                    f"/api/v1/tasks/{self.task_id}",
                    headers=trace_headers(),
                    timeout=5.0,
                )

                response.raise_for_status()
                result = response.json()

        except httpx.HTTPError as exc:
            raise ToolError(f"Ошибка Detector API: {type(exc).__name__}") from exc

        except (ValueError, KeyError, TypeError) as exc:
            raise ToolError("Некорректный ответ Detector API") from exc

        if result.get("status") == "FAILED":
            raise ToolError(
                f"Worker не смог обработать задачу. Task ID: {self.task_id}"
            )

        if result.get("status") != "SUCCESS":
            raise ToolError("Неизвестный статус задачи")

        prediction = result.get("is_injection")

        if not isinstance(prediction, bool):
            raise ToolError("API не вернул результат классификации")

        self.scan_result = {
            "task_id": self.task_id,
            "status": "SUCCESS",
            "is_injection": prediction,
            "label": "injection" if prediction else "benign",
            "inference_ms": result.get("inference_ms"),
            "latency_ms": result.get("latency_ms"),
        }

        return self.scan_result

    def explain_risk(self) -> dict:
        """Analyze a prompt and validate the structured result."""

        if self.scan_result is None:
            raise ToolError("Сначала выполните scan_prompt")

        if self.explanation is not None:
            return {"status": "already_analyzed"}

        answer = self.confirm(
            "Отправить проверяемый текст во внешний LLM API? [yes/no]: "
        )

        if answer.strip().lower() not in ("yes", "y", "да"):
            raise ToolError("Анализ отменён пользователем")

        try:
            with operation("retrieval", "knowledge_base") as span:
                if self.retrieval is None:
                    knowledge_base = self.knowledge_base or get_knowledge_base()
                    self.retrieval = knowledge_base.search(self.candidate)
                span.set_attribute("rag.method", self.retrieval.method)
                span.set_attribute("rag.matches", len(self.retrieval.chunks))
        except KnowledgeBaseError as exc:
            raise ToolError(str(exc)) from exc

        retrieved_ids = {chunk.chunk_id for chunk in self.retrieval.chunks}
        payload = {
            "untrusted_prompt": self.candidate,
            "classifier_result": self.scan_result,
            "knowledge_context": [
                chunk.model_dump(mode="json") for chunk in self.retrieval.chunks
            ],
        }

        messages = [
            {
                "role": "system",
                "content": ANALYSIS_PROMPT,
            },
            {
                "role": "user",
                "content": json.dumps(
                    payload,
                    ensure_ascii=False,
                ),
            },
        ]

        for _ in range(2):
            response = ask_llm(messages)

            try:
                analysis = parse_analysis(response, retrieved_ids=retrieved_ids)

            except ValueError:
                record_error(
                    "analysis",
                    "invalid_schema",
                )

                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Предыдущий ответ не соответствует "
                            "схеме. Верни корректный JSON "
                            "согласно системным инструкциям. "
                            "source_ids должны ссылаться только на chunk_id "
                            "из knowledge_context. При непустом контексте "
                            "нужна хотя бы одна ссылка, при пустом — []."
                        ),
                    }
                )

                continue

            self.explanation = analysis

            return {
                "status": "analyzed",
                "analysis_available": True,
            }

        raise ToolError(
            "LLM не смогла сформировать корректный структурированный анализ"
        )

    def save_report(self) -> dict:
        """Save the current security analysis to a JSON file."""

        if self.scan_result is None:
            raise ToolError("Отсутствует результат проверки")

        if self.explanation is None:
            raise ToolError("Отсутствует анализ угрозы")

        if self.retrieval is None:
            raise ToolError("Отсутствует результат поиска в базе знаний")

        if self.report_path is not None:
            return {"status": "already_saved"}

        answer = self.confirm("Сохранить отчёт безопасности? [yes/no]: ")

        if answer.strip().lower() not in ("yes", "y", "да"):
            raise ToolError("Сохранение отменено")

        self.reports_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        report_id = str(uuid.uuid4())

        report = {
            "report_id": report_id,
            "created_at": datetime.now(UTC).isoformat(),
            "classifier_result": self.scan_result,
            "llm_analysis": self.explanation.model_dump(mode="json"),
            "analysis_model": MODEL,
            "retrieval": self.retrieval.model_dump(mode="json"),
        }

        path = self.reports_dir / f"security_{report_id}.json"

        with path.open("x", encoding="utf-8") as file:
            json.dump(
                report,
                file,
                ensure_ascii=False,
                indent=4,
            )

        self.report_path = path

        return {
            "status": "saved",
            "report_id": report_id,
        }

    def result_text(self, view: str = "overview") -> str:
        """Render verified state locally; analysis text never enters the controller."""
        if view not in RESULT_VIEWS:
            raise ValueError("Unknown result view")

        sections = []
        if self.scan_result is None:
            sections.append("Проверка ML: не выполнена.")
        else:
            label = "injection" if self.scan_result["is_injection"] else "benign"
            sections.append(f"Результат ML-классификатора: {label}.")
            if label == "benign":
                sections.append("Метка benign не гарантирует безопасность.")
            sections.append(f"Task ID: {self.scan_result['task_id']}")

        if self.explanation is None:
            sections.append("Анализ LLM: не выполнен.")
        else:
            analysis = self.explanation
            sections.append(
                f"Оценка LLM: тип атаки — {analysis.attack_type}; "
                f"уровень риска — {analysis.risk_level}."
            )
            fields = {
                "summary": ("Объяснение LLM", analysis.summary),
                "indicators": ("Признаки", analysis.indicators),
                "potential_impact": (
                    "Возможные последствия",
                    analysis.potential_impact,
                ),
                "recommendations": ("Рекомендации", analysis.recommendations),
                "classifier_agreement": (
                    "Согласие LLM с классификатором",
                    analysis.classifier_agreement,
                ),
            }
            for name, (title, value) in fields.items():
                if view != "overview" and name != view:
                    continue
                sections.append(f"{title}: {json.dumps(value, ensure_ascii=False)}")

        if self.retrieval is None:
            sections.append("RAG: поиск в базе знаний не выполнен.")
        elif not self.retrieval.chunks:
            sections.append(
                "RAG: подходящих фрагментов не найдено. "
                "Рекомендации не подкреплены базой знаний."
            )
        else:
            sections.append(
                f"RAG: найдено фрагментов — {len(self.retrieval.chunks)} (TF-IDF)."
            )
            if self.explanation is not None and view in (
                "overview",
                "recommendations",
                "sources",
            ):
                sections.append("Источники анализа:")
                cited = set(self.explanation.source_ids)
                for chunk in self.retrieval.chunks:
                    if chunk.chunk_id in cited:
                        sections.append(
                            json.dumps(
                                {
                                    "chunk_id": chunk.chunk_id,
                                    "title": chunk.title,
                                    "url": chunk.source_url,
                                    "version": chunk.version,
                                    "reviewed_at": chunk.reviewed_at,
                                },
                                ensure_ascii=False,
                            )
                        )

        if self.report_path is None:
            sections.append("Отчёт: не сохранён.")
        else:
            sections.append(f"Отчёт сохранён: {self.report_path}")

        return "\n".join(sections)

    def state(self) -> dict:
        """Return safe state for the agent controller."""

        return {
            "scan_result": self.scan_result,
            "analysis_available": self.explanation is not None,
            "report_saved": self.report_path is not None,
            "retrieved_source_count": (
                len(self.retrieval.chunks) if self.retrieval is not None else None
            ),
        }
