"""Deterministic API app for PostgreSQL/Redis/Go reliability smoke tests."""

import os
import time

from src.api.app import create_app
from src.runtime.entry import RuntimeEntryResult
from src.runtime.models import TaskStatus


def _submitter(request, tenant_id):
    store = app.state.runtime_store
    delay_ms = max(0, min(int(os.getenv("RECRUIT_SMOKE_DELAY_MS", "100")), 5000))
    time.sleep(delay_ms / 1000)
    session = store.create_session({"tenant_id": tenant_id, "smoke": True})
    task = store.create_task(session.session_id, {"jd_length": len(request.jd_text), "summary_only": True})
    output = {"status": "ok", "candidate_count": 1, "report_count": 1, "summary_only": True}
    store.update_task_status(task.task_id, TaskStatus.COMPLETED, result=output)
    return RuntimeEntryResult(
        status="ok",
        session_id=session.session_id,
        task_id=task.task_id,
        thread_id=task.thread_id,
        runner_used="cross_service_smoke",
        task_status="completed",
        event_count=len(store.list_events_by_task(task.task_id)),
        output_summary=output,
    )


database_url = os.environ["RECRUIT_RUNTIME_DATABASE_URL"]
redis_url = os.environ["RECRUIT_REDIS_URL"]
worker_token = os.environ["RECRUIT_WORKER_TOKEN"]

app = create_app(
    database_url=database_url,
    redis_url=redis_url,
    worker_token=worker_token,
    internal_workers_enabled=False,
    runtime_submitter=_submitter,
    db_path=os.getenv("RECRUIT_SMOKE_SQLITE_PATH", "storage/sqlite/reliability_smoke.sqlite"),
    queue_max_size=1000,
)
