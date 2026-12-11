"""HTTP boundary: server-generated IDs, 202 / 422 / 503 and no PENDING ghosts."""

import json
import logging
import uuid
from unittest.mock import AsyncMock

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
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        client.publish = publish
        client.store = store
        yield client
    await store.close()


async def test_accepts_validates_and_returns_location(api):
    response = await api.post("/api/v1/tasks", json={"text": "hi"})
    assert response.status_code == 202
    task_id = response.json()["task_id"]
    assert str(uuid.UUID(task_id)) == task_id
    assert response.headers["Location"] == f"/api/v1/tasks/{task_id}"
    assert response.json()["status"] == "PENDING"
    assert (await api.post("/api/v1/tasks", json={"text": ""})).status_code == 422
    assert api.publish.await_count == 1
    body = api.publish.await_args.args[2]
    assert body["task_id"] == task_id and "created_at" in body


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


async def test_status_endpoint_follows_lifecycle(api):
    assert (await api.get("/api/v1/tasks/nope")).status_code == 404
    response = await api.post("/api/v1/tasks", json={"text": "hi"})
    task_id = response.json()["task_id"]
    assert (await api.get(f"/api/v1/tasks/{task_id}")).json()["status"] == "PENDING"
    await api.store.save(task_id, "hi", True, 12.5, 40.0)
    done = (await api.get(f"/api/v1/tasks/{task_id}")).json()
    assert done["status"] == "SUCCESS" and done["label"] == "injection"
    assert done["inference_ms"] == 12.5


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


async def test_overload_is_immediate_503_with_retry_after_and_no_pending(api):
    api.publish.side_effect = TimeoutError()
    response = await api.post("/api/v1/tasks", json={"text": "hi"})
    assert response.status_code == 503
    assert int(response.headers["Retry-After"]) == tasks.pipeline_settings.retry_after
    task_id = response.json()["detail"]["task_id"]
    assert str(uuid.UUID(task_id)) == task_id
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
            "/api/v1/tasks", json={"text": "sensitive task content"}
        )
    finally:
        tasks.logger.removeHandler(handler)
    assert response.status_code == 503
    assert len(entries) == 1
    assert entries[0]["task_id"] == response.json()["detail"]["task_id"]
    assert entries[0]["level"] == "WARNING"
    assert "sensitive task content" not in json.dumps(entries)
