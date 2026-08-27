import json
from typing import Any, Dict, List, Mapping, Optional, Protocol, Tuple


class APITaskStateStore(Protocol):
    def create(self, record: Mapping[str, Any], request_payload: Mapping[str, Any]) -> None: ...
    def update(self, record: Mapping[str, Any]) -> None: ...
    def get(self, task_id: str) -> Optional[Tuple[Dict[str, Any], Dict[str, Any]]]: ...
    def find_idempotency(self, tenant_id: str, key: str) -> Optional[Tuple[Dict[str, Any], Dict[str, Any]]]: ...
    def list_recoverable(self) -> List[Tuple[Dict[str, Any], Dict[str, Any]]]: ...
    def delete(self, task_id: str) -> None: ...
    def claim(self, task_id: str) -> bool: ...


class PostgreSQLAPITaskStateStore:
    """Durable API task/request state; PostgreSQL remains the source of truth."""

    def __init__(self, database_url: str, *, initialize: bool = True):
        self.database_url = database_url
        if initialize:
            self._init_db()

    def _connect(self):
        try:
            import psycopg
            from psycopg.rows import dict_row
        except ImportError as exc:
            raise RuntimeError("API task persistence requires psycopg") from exc
        return psycopg.connect(self.database_url, row_factory=dict_row)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS api_tasks (
                    task_id UUID PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL,
                    request_fingerprint TEXT NOT NULL,
                    task_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    record_json JSONB NOT NULL,
                    request_json JSONB NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                    updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
                    UNIQUE (tenant_id, idempotency_key)
                )"""
            )
            conn.execute("CREATE INDEX IF NOT EXISTS ix_api_tasks_status ON api_tasks(status, updated_at)")

    @staticmethod
    def _json(value: Mapping[str, Any]) -> str:
        return json.dumps(dict(value), ensure_ascii=False, default=str)

    @staticmethod
    def _pair(row) -> Optional[Tuple[Dict[str, Any], Dict[str, Any]]]:
        if row is None:
            return None
        return dict(row["record_json"]), dict(row["request_json"])

    def create(self, record: Mapping[str, Any], request_payload: Mapping[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO api_tasks
                (task_id, tenant_id, idempotency_key, request_fingerprint, task_type,
                 status, record_json, request_json, created_at, updated_at)
                VALUES (%s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s, now())""",
                (record["task_id"], record["tenant_id"], record["idempotency_key"],
                 record["request_fingerprint"], record["task_type"], record["status"],
                 self._json(record), self._json(request_payload), record["created_at"]),
            )

    def update(self, record: Mapping[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """UPDATE api_tasks SET status = %s, record_json = %s::jsonb,
                updated_at = now() WHERE task_id = %s""",
                (record["status"], self._json(record), record["task_id"]),
            )

    def get(self, task_id: str):
        with self._connect() as conn:
            row = conn.execute("SELECT record_json, request_json FROM api_tasks WHERE task_id = %s", (task_id,)).fetchone()
        return self._pair(row)

    def find_idempotency(self, tenant_id: str, key: str):
        with self._connect() as conn:
            row = conn.execute(
                "SELECT record_json, request_json FROM api_tasks WHERE tenant_id = %s AND idempotency_key = %s",
                (tenant_id, key),
            ).fetchone()
        return self._pair(row)

    def list_recoverable(self):
        with self._connect() as conn:
            rows = conn.execute(
                """SELECT record_json, request_json FROM api_tasks
                WHERE status IN ('queued', 'running', 'cancel_requested') ORDER BY created_at, task_id"""
            ).fetchall()
        return [self._pair(row) for row in rows]

    def delete(self, task_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM api_tasks WHERE task_id = %s", (task_id,))

    def claim(self, task_id: str) -> bool:
        with self._connect() as conn:
            cursor = conn.execute(
                """UPDATE api_tasks SET status = 'running',
                record_json = jsonb_set(record_json, '{status}', '"running"'::jsonb),
                updated_at = now() WHERE task_id = %s AND status = 'queued'""",
                (task_id,),
            )
            return cursor.rowcount == 1
