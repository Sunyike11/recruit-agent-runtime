import json
import uuid
from typing import Dict, List, Optional

from src.runtime.models import Event, Session, Task, TaskStatus, utc_now


class PostgreSQLDependencyError(RuntimeError):
    pass


class PostgreSQLRuntimeStore:
    """PostgreSQL runtime fact store. Connections are intentionally short-lived."""

    def __init__(self, database_url: str, *, initialize: bool = True):
        if not database_url.startswith(("postgresql://", "postgres://")):
            raise ValueError("PostgreSQL database URL must use postgresql:// or postgres://")
        self.database_url = database_url
        if initialize:
            self._init_db()

    def _connect(self):
        try:
            import psycopg
            from psycopg.rows import dict_row
        except ImportError as exc:
            raise PostgreSQLDependencyError(
                "PostgreSQL support requires psycopg; install requirements.txt"
            ) from exc
        return psycopg.connect(self.database_url, row_factory=dict_row)

    def _init_db(self) -> None:
        statements = [
            """CREATE TABLE IF NOT EXISTS runtime_sessions (
                session_id UUID PRIMARY KEY, created_at TIMESTAMPTZ NOT NULL,
                metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb)""",
            """CREATE TABLE IF NOT EXISTS runtime_tasks (
                task_id UUID PRIMARY KEY, session_id UUID NOT NULL REFERENCES runtime_sessions(session_id),
                thread_id TEXT NOT NULL, status TEXT NOT NULL, input_json JSONB NOT NULL,
                output_json JSONB, error TEXT, created_at TIMESTAMPTZ NOT NULL,
                updated_at TIMESTAMPTZ NOT NULL)""",
            """CREATE INDEX IF NOT EXISTS ix_runtime_tasks_session_created
                ON runtime_tasks(session_id, created_at, task_id)""",
            """CREATE TABLE IF NOT EXISTS runtime_events (
                event_id UUID PRIMARY KEY, session_id UUID, task_id UUID,
                event_type TEXT NOT NULL, payload_json JSONB NOT NULL DEFAULT '{}'::jsonb,
                created_at TIMESTAMPTZ NOT NULL)""",
            """CREATE INDEX IF NOT EXISTS ix_runtime_events_task_created
                ON runtime_events(task_id, created_at, event_id)""",
            """CREATE TABLE IF NOT EXISTS runtime_graph_checkpoints (
                checkpoint_id UUID PRIMARY KEY, task_id UUID, thread_id TEXT,
                checkpoint_ref TEXT, created_at TIMESTAMPTZ NOT NULL,
                metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb)""",
            """CREATE TABLE IF NOT EXISTS runtime_human_feedback (
                feedback_id UUID PRIMARY KEY, task_id UUID NOT NULL,
                feedback_type TEXT NOT NULL, payload_json JSONB NOT NULL,
                created_at TIMESTAMPTZ NOT NULL)""",
        ]
        with self._connect() as conn:
            with conn.cursor() as cur:
                for statement in statements:
                    cur.execute(statement)

    @staticmethod
    def _json(value):
        return json.dumps(value, ensure_ascii=False, default=str)

    def create_session(self, metadata=None) -> Session:
        session = Session(session_id=str(uuid.uuid4()), metadata=metadata or {})
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO runtime_sessions VALUES (%s, %s, %s::jsonb)",
                (session.session_id, session.created_at, self._json(session.metadata)),
            )
        self.append_event("session_created", session_id=session.session_id)
        return session

    def get_session(self, session_id: str) -> Session:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM runtime_sessions WHERE session_id = %s", (session_id,)).fetchone()
        if row is None:
            raise KeyError(session_id)
        return Session(str(row["session_id"]), row["created_at"], dict(row["metadata_json"] or {}))

    def list_sessions(self) -> List[Session]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM runtime_sessions ORDER BY created_at, session_id").fetchall()
        return [Session(str(r["session_id"]), r["created_at"], dict(r["metadata_json"] or {})) for r in rows]

    def create_task(self, session_id: str, input_payload: Dict, thread_id: Optional[str] = None) -> Task:
        self.get_session(session_id)
        task = Task(str(uuid.uuid4()), session_id, thread_id or str(uuid.uuid4()), input_payload)
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO runtime_tasks
                (task_id, session_id, thread_id, status, input_json, output_json, error, created_at, updated_at)
                VALUES (%s, %s, %s, %s, %s::jsonb, NULL, NULL, %s, %s)""",
                (task.task_id, task.session_id, task.thread_id, task.status.value,
                 self._json(task.input), task.created_at, task.updated_at),
            )
        self.append_event("task_created", session_id=session_id, task_id=task.task_id, payload={"thread_id": task.thread_id})
        return task

    def _task(self, row) -> Task:
        status = TaskStatus(row["status"])
        return Task(str(row["task_id"]), str(row["session_id"]), str(row["thread_id"]),
                    dict(row["input_json"] or {}), status, row["created_at"], row["updated_at"],
                    row["output_json"], row["error"], [status])

    def get_task(self, task_id: str) -> Task:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM runtime_tasks WHERE task_id = %s", (task_id,)).fetchone()
        if row is None:
            raise KeyError(task_id)
        return self._task(row)

    def list_tasks_by_session(self, session_id: str) -> List[Task]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM runtime_tasks WHERE session_id = %s ORDER BY created_at, task_id", (session_id,)
            ).fetchall()
        return [self._task(row) for row in rows]

    def update_task_status(self, task_id: str, status: TaskStatus, result=None, error: Optional[str] = None) -> Task:
        current = self.get_task(task_id)
        output = result if result is not None else current.result
        with self._connect() as conn:
            conn.execute(
                """UPDATE runtime_tasks SET status = %s, output_json = %s::jsonb,
                error = %s, updated_at = %s WHERE task_id = %s""",
                (status.value, self._json(output) if output is not None else None, error, utc_now(), task_id),
            )
        return self.get_task(task_id)

    def append_event(self, event_type: str, session_id=None, task_id=None, payload=None) -> Event:
        event = Event(str(uuid.uuid4()), event_type, session_id, task_id, payload or {})
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO runtime_events
                (event_id, session_id, task_id, event_type, payload_json, created_at)
                VALUES (%s, %s, %s, %s, %s::jsonb, %s)""",
                (event.event_id, event.session_id, event.task_id, event.event_type,
                 self._json(event.payload), event.created_at),
            )
        return event

    def list_events(self, session_id: Optional[str] = None, task_id: Optional[str] = None) -> List[Event]:
        clauses, params = [], []
        if session_id is not None:
            clauses.append("session_id = %s"); params.append(session_id)
        if task_id is not None:
            clauses.append("task_id = %s"); params.append(task_id)
        query = "SELECT * FROM runtime_events"
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY created_at, event_id"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
        return [Event(str(r["event_id"]), r["event_type"],
                      str(r["session_id"]) if r["session_id"] else None,
                      str(r["task_id"]) if r["task_id"] else None,
                      dict(r["payload_json"] or {}), r["created_at"]) for r in rows]

    def list_events_by_task(self, task_id: str) -> List[Event]:
        return self.list_events(task_id=task_id)

    def record_graph_checkpoint(self, task_id: str, thread_id: str, checkpoint_ref: str, metadata=None) -> Dict:
        item = {"checkpoint_id": str(uuid.uuid4()), "task_id": task_id, "thread_id": thread_id,
                "checkpoint_ref": checkpoint_ref, "created_at": utc_now(), "metadata": metadata or {}}
        with self._connect() as conn:
            conn.execute("""INSERT INTO runtime_graph_checkpoints VALUES
                (%s, %s, %s, %s, %s, %s::jsonb)""",
                (item["checkpoint_id"], task_id, thread_id, checkpoint_ref,
                 item["created_at"], self._json(item["metadata"])))
        return item

    def list_graph_checkpoints_by_task(self, task_id: str) -> List[Dict]:
        with self._connect() as conn:
            rows = conn.execute("""SELECT * FROM runtime_graph_checkpoints WHERE task_id = %s
                ORDER BY created_at, checkpoint_id""", (task_id,)).fetchall()
        return [{"checkpoint_id": str(r["checkpoint_id"]), "task_id": str(r["task_id"]),
                 "thread_id": str(r["thread_id"]), "checkpoint_ref": r["checkpoint_ref"],
                 "created_at": r["created_at"], "metadata": dict(r["metadata_json"] or {})} for r in rows]

    def add_human_feedback(self, task_id: str, feedback_type: str, payload) -> Dict:
        task = self.get_task(task_id)
        item = {"feedback_id": str(uuid.uuid4()), "task_id": task_id,
                "feedback_type": feedback_type, "payload": payload, "created_at": utc_now()}
        with self._connect() as conn:
            conn.execute("""INSERT INTO runtime_human_feedback VALUES
                (%s, %s, %s, %s::jsonb, %s)""",
                (item["feedback_id"], task_id, feedback_type, self._json(payload), item["created_at"]))
        self.append_event("feedback_added", session_id=task.session_id, task_id=task_id,
                          payload={"feedback_id": item["feedback_id"], "feedback_type": feedback_type})
        return item

    def list_human_feedback_by_task(self, task_id: str) -> List[Dict]:
        with self._connect() as conn:
            rows = conn.execute("""SELECT * FROM runtime_human_feedback WHERE task_id = %s
                ORDER BY created_at, feedback_id""", (task_id,)).fetchall()
        return [{"feedback_id": str(r["feedback_id"]), "task_id": str(r["task_id"]),
                 "feedback_type": r["feedback_type"], "payload": dict(r["payload_json"] or {}),
                 "created_at": r["created_at"]} for r in rows]
