import logging
import time
from contextlib import contextmanager

from opentelemetry import trace
from opentelemetry.propagate import inject
from opentelemetry.trace import StatusCode

from mlops.otel_metrics import init_metrics, shutdown_metrics
from src.core.logging import setup_logging
from src.core.tracing import configure_tracing, shutdown_tracing

logger = logging.getLogger(__name__)
tracer = trace.get_tracer(__name__)

_metrics = None


def start_telemetry():
    global _metrics

    if _metrics is not None:
        return

    setup_logging("agent")

    logging.getLogger("openai").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)

    configure_tracing("agent")
    _metrics = init_metrics("agent")

    logger.info("Agent telemetry initialized")


def stop_telemetry():
    global _metrics

    shutdown_metrics()
    shutdown_tracing()

    _metrics = None


def add_metric(name, value=1, attributes=None):
    if _metrics is not None:
        _metrics[name].add(value, attributes or {})


def record_metric(name, value, attributes=None):
    if _metrics is not None:
        _metrics[name].record(value, attributes or {})


def record_error(stage, reason):
    add_metric(
        "errors_total",
        1,
        {
            "stage": stage,
            "reason": reason,
        },
    )


def trace_headers():
    headers = {}
    inject(headers)
    return headers


@contextmanager
def operation(kind, name):
    started = time.perf_counter()

    with tracer.start_as_current_span(
        f"agent.{kind}.{name}",
        record_exception=False,
        set_status_on_exception=False,
    ) as span:
        if kind == "request":
            add_metric("requests_total")

        elif kind == "tool":
            add_metric(
                "tool_calls_total",
                1,
                {"tool": name},
            )

        logger.info(
            "Agent operation started: %s.%s",
            kind,
            name,
        )

        try:
            yield span

        except Exception:
            span.set_status(StatusCode.ERROR)
            record_error(kind, "execution_failed")

            logger.warning(
                "Agent operation failed: %s.%s",
                kind,
                name,
            )

            raise

        finally:
            duration = time.perf_counter() - started

            if kind == "llm":
                record_metric(
                    "llm_duration",
                    duration,
                    {"model": name},
                )

            logger.info(
                "Agent operation finished: %s.%s, duration=%.3fs",
                kind,
                name,
                duration,
            )
