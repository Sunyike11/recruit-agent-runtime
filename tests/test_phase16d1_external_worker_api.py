from fastapi.testclient import TestClient

from src.api.app import create_app
from src.runtime.entry import RuntimeEntryResult
from src.runtime.models import TaskStatus
from src.runtime.sqlite_store import SQLiteRuntimeStore


def _submitter(store):
    def submit(request, tenant_id):
        session = store.create_session({"tenant_id": tenant_id})
        task = store.create_task(session.session_id, {"jd_length": len(request.jd_text)})
        store.update_task_status(task.task_id, TaskStatus.COMPLETED, result={"status": "ok"})
        return RuntimeEntryResult(
            status="ok", session_id=session.session_id, task_id=task.task_id,
            thread_id=task.thread_id, runner_used="test", task_status="completed",
            event_count=1, output_summary={"status": "ok", "summary_only": True},
        )
    return submit


def test_external_worker_endpoint_requires_token_and_executes(tmp_path):
    store = SQLiteRuntimeStore(tmp_path / "runtime.sqlite3")
    app = create_app(
        store=store,
        db_path=str(tmp_path / "runtime.sqlite3"),
        runtime_submitter=_submitter(store),
        internal_workers_enabled=False,
        worker_token="worker-secret",
    )
    with TestClient(app) as client:
        created = client.post(
            "/matching/tasks",
            headers={"X-Tenant-ID": "tenant_a", "Idempotency-Key": "external-1"},
            json={"jd_text": "Python engineer"},
        ).json()
        task_id = created["task_id"]
        assert client.post(f"/internal/worker/tasks/{task_id}/execute").status_code == 401
        response = client.post(
            f"/internal/worker/tasks/{task_id}/execute",
            headers={"X-Worker-Token": "worker-secret", "X-Worker-ID": "go-test"},
        )
        assert response.status_code == 200
        assert response.json()["status"] == "completed"
        assert response.json()["executed"] is True


def test_external_worker_endpoint_disabled_without_server_token(tmp_path):
    store = SQLiteRuntimeStore(tmp_path / "runtime.sqlite3")
    app = create_app(store=store, db_path=str(tmp_path / "runtime.sqlite3"), worker_token=None)
    with TestClient(app) as client:
        response = client.post(
            "/internal/worker/tasks/missing/execute",
            headers={"X-Worker-Token": "anything"},
        )
        assert response.status_code == 503
