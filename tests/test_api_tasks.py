"""HTTP boundary: task lifecycle, generated IDs and backpressure."""

import json
import logging
from unittest.mock import AsyncMock
from uuid import UUID

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from mlops.db import ResultStore
from src.api.v1.routes import tasks
from src.core.logging import JsonFormatter


@pytest.fixture
async def api(tmp_path, monkeypatch):
    store = ResultStore(f"sqlite+aiosqlite:///{tmp_path}/api.db")
    await store.initialize()

    publish = AsyncMock()

    monkeypatch.setattr(tasks, "store", store)
    monkeypatch.setattr(tasks, "publish_task", publish)

    app = FastAPI()
    app.include_router(tasks.router)

    async with AsyncClient(
        transport=ASGITransport(app=app),
        base_url="http://test",
    ) as client:
        client.publish = publish
        client.store = store
        yield client

    await store.close()


async def test_accepts_validates_and_returns_location(api):
    response = await api.post(
        "/api/v1/tasks",
        json={"text": "hi"},
    )

    assert response.status_code == 202

    data = response.json()
    task_id = data["task_id"]

    assert str(UUID(task_id)) == task_id
    assert response.headers["Location"] == f"/api/v1/tasks/{task_id}"
    assert data["status"] == "PENDING"

    assert (await api.post("/api/v1/tasks", json={"text": ""})).status_code == 422

    assert api.publish.await_count == 1

    body = api.publish.await_args.args[2]

    assert body["task_id"] == task_id
    assert "created_at" in body


async def test_status_endpoint_follows_lifecycle(api):
    assert (await api.get("/api/v1/tasks/nope")).status_code == 404

    response = await api.post(
        "/api/v1/tasks",
        json={"text": "hi"},
    )

    assert response.status_code == 202
    task_id = response.json()["task_id"]

    pending = await api.get(f"/api/v1/tasks/{task_id}")

    assert pending.status_code == 200
    assert pending.json()["status"] == "PENDING"

    await api.store.save(task_id, "hi", True, 12.5, 40.0)

    response = await api.get(f"/api/v1/tasks/{task_id}")

    assert response.status_code == 200

    done = response.json()

    assert done["status"] == "SUCCESS"
    assert done["label"] == "injection"
    assert done["is_injection"] is True
    assert done["inference_ms"] == 12.5


async def test_status_endpoint_returns_failed(api):
    response = await api.post(
        "/api/v1/tasks",
        json={"text": "bad input"},
    )

    assert response.status_code == 202

    task_id = response.json()["task_id"]

    await api.store.save_failed(
        task_id=task_id,
        task_text="bad input",
        error=ValueError("Model inference failed"),
    )

    response = await api.get(f"/api/v1/tasks/{task_id}")

    assert response.status_code == 200
    assert response.json()["status"] == "FAILED"


async def test_overload_is_immediate_503_with_retry_after_and_no_pending(api):
    api.publish.side_effect = TimeoutError()

    response = await api.post(
        "/api/v1/tasks",
        json={"text": "hi"},
    )

    assert response.status_code == 503
    assert int(response.headers["Retry-After"]) == (tasks.pipeline_settings.retry_after)

    task_id = response.json()["detail"]["task_id"]

    assert str(UUID(task_id)) == task_id
    assert api.publish.await_count == 1

    assert await api.store.get(task_id) is None

    assert (await api.get(f"/api/v1/tasks/{task_id}")).status_code == 404


async def test_503_log_contains_context_without_task_content(api):
    entries = []

    class Capture(logging.Handler):
        def emit(self, record):
            entries.append(json.loads(JsonFormatter("api", "test").format(record)))

    handler = Capture()

    tasks.logger.addHandler(handler)
    api.publish.side_effect = TimeoutError("sensitive task content")

    try:
        response = await api.post(
            "/api/v1/tasks",
            json={"text": "sensitive task content"},
        )
    finally:
        tasks.logger.removeHandler(handler)

    assert response.status_code == 503

    task_id = response.json()["detail"]["task_id"]

    assert len(entries) == 1
    assert entries[0]["task_id"] == task_id
    assert entries[0]["level"] == "WARNING"
    assert "sensitive task content" not in json.dumps(entries)


async def test_retry_after_503_creates_new_task(api):
    api.publish.side_effect = [TimeoutError(), None]

    first = await api.post(
        "/api/v1/tasks",
        json={"text": "hi"},
    )

    second = await api.post(
        "/api/v1/tasks",
        json={"text": "hi"},
    )

    assert first.status_code == 503
    assert second.status_code == 202

    first_id = first.json()["detail"]["task_id"]
    second_id = second.json()["task_id"]

    assert first_id != second_id
    assert await api.store.get(first_id) is None
    assert (await api.store.get(second_id)).status == "PENDING"

    assert api.publish.await_count == 2


async def test_repeat_text_after_finished_task_creates_new_task(api):
    first = await api.post(
        "/api/v1/tasks",
        json={"text": "hi"},
    )

    assert first.status_code == 202

    first_id = first.json()["task_id"]

    await api.store.save(first_id, "hi", False)

    second = await api.post(
        "/api/v1/tasks",
        json={"text": "hi"},
    )

    assert second.status_code == 202

    second_id = second.json()["task_id"]

    assert first_id != second_id
    assert second.json()["status"] == "PENDING"
    assert api.publish.await_count == 2

    original = await api.get(f"/api/v1/tasks/{first_id}")

    assert original.status_code == 200
    assert original.json()["status"] == "SUCCESS"
    assert original.json()["label"] == "benign"


async def test_different_requests_receive_unique_task_ids(api):
    first = await api.post(
        "/api/v1/tasks",
        json={"text": "one"},
    )

    second = await api.post(
        "/api/v1/tasks",
        json={"text": "two"},
    )

    assert first.status_code == 202
    assert second.status_code == 202

    first_id = first.json()["task_id"]
    second_id = second.json()["task_id"]

    assert first_id != second_id

    assert (await api.store.get(first_id)).text == "one"
    assert (await api.store.get(second_id)).text == "two"


async def test_failed_new_publish_keeps_older_pending_row(api):
    first = await api.post(
        "/api/v1/tasks",
        json={"text": "hi"},
    )

    assert first.status_code == 202

    first_id = first.json()["task_id"]

    api.publish.side_effect = TimeoutError()

    second = await api.post(
        "/api/v1/tasks",
        json={"text": "hi"},
    )

    assert second.status_code == 503

    second_id = second.json()["detail"]["task_id"]

    assert first_id != second_id
    assert (await api.store.get(first_id)).status == "PENDING"
    assert await api.store.get(second_id) is None


async def test_client_cannot_supply_id_and_repeated_posts_create_distinct_tasks(api):
    rejected = await api.post(
        "/api/v1/tasks", json={"text": "hi", "task_id": "client-id"}
    )
    assert rejected.status_code == 422
    assert api.publish.await_count == 0
    first = await api.post("/api/v1/tasks", json={"text": "hi"})
    second = await api.post("/api/v1/tasks", json={"text": "hi"})
    assert first.status_code == second.status_code == 202
    assert first.json()["task_id"] != second.json()["task_id"]
    assert api.publish.await_count == 2


async def test_failed_result_is_exposed_by_status_endpoint(api):
    response = await api.post("/api/v1/tasks", json={"text": "hi"})
    task_id = response.json()["task_id"]
    await api.store.save_failed(task_id, "hi", ValueError("inference failed"))
    result = await api.get(f"/api/v1/tasks/{task_id}")
    assert result.status_code == 200
    body = result.json()
    assert body["status"] == "FAILED"
    assert body["error_message"] == "inference failed"
    assert body["finished_at"] is not None
    assert body["is_injection"] is None
