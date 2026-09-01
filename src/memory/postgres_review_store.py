import json
from datetime import date, datetime
from typing import Any

from src.memory.review_loop import ReviewMemoryStore


JSON_COLUMNS = {
    "correction_json", "claim_ids_json", "metadata_json", "reason_codes_json",
    "tags_json", "provenance_json",
}

_JSON_PARAM_INDEXES = {
    "feedback_records": (11, 12, 16),
    "review_items": (10, 15),
    "human_decisions": (4,),
    "memory_candidates": (8, 10),
    "governed_memories": (9, 17),
}

_OPTIONAL_TIMESTAMP_INDEXES = {
    "review_items": (13,),
    "human_decisions": (8,),
    "memory_candidates": (12, 15),
    "governed_memories": (13, 15),
}


def _normalize_row(row):
    if row is None:
        return None
    output = dict(row)
    for key, value in list(output.items()):
        if key in JSON_COLUMNS and isinstance(value, (dict, list)):
            output[key] = json.dumps(value, ensure_ascii=False)
        elif isinstance(value, (datetime, date)):
            output[key] = value.isoformat()
    return output


class _CursorAdapter:
    def __init__(self, cursor):
        self.cursor = cursor

    def fetchone(self):
        return _normalize_row(self.cursor.fetchone())

    def fetchall(self):
        return [_normalize_row(row) for row in self.cursor.fetchall()]

    @property
    def rowcount(self):
        return self.cursor.rowcount


class _ConnectionAdapter:
    def __init__(self, connection):
        self.connection = connection

    def __enter__(self):
        self.connection.__enter__()
        return self

    def __exit__(self, exc_type, exc, tb):
        return self.connection.__exit__(exc_type, exc, tb)

    def execute(self, sql, params=()):
        query = str(sql).replace("?", "%s").replace(", rowid DESC", "").replace(", rowid", "")
        compact = " ".join(query.split())
        if compact.startswith("SELECT * FROM review_items WHERE tenant_id = %s AND review_id = %s"):
            query = query.rstrip().rstrip(";") + " FOR UPDATE"
        if compact.startswith("SELECT * FROM memory_candidates WHERE tenant_id = %s AND memory_candidate_id = %s"):
            query = query.rstrip().rstrip(";") + " FOR UPDATE"
        if compact.startswith("SELECT MAX(version) AS v FROM governed_memories") and params:
            self.connection.execute("SELECT pg_advisory_xact_lock(hashtext(%s))", (params[0],))
        return _CursorAdapter(self.connection.execute(query, self._adapt_params(compact, params)))

    @staticmethod
    def _adapt_params(compact_query, params):
        values = list(params)
        if not compact_query.startswith("INSERT INTO "):
            return params
        table = compact_query.split()[2]
        if table in _JSON_PARAM_INDEXES:
            from psycopg.types.json import Jsonb

            for index in _JSON_PARAM_INDEXES[table]:
                values[index] = Jsonb(json.loads(values[index]))
        for index in _OPTIONAL_TIMESTAMP_INDEXES.get(table, ()):
            if values[index] == "":
                values[index] = None
        return tuple(values)


class ReviewMemoryPostgreSQLStore(ReviewMemoryStore):
    """PostgreSQL backend sharing the governed review/memory domain logic."""

    def __init__(self, database_url: str, *, initialize: bool = True):
        self.database_url = database_url
        if initialize:
            self._init_db()

    def _connect(self):
        import psycopg
        from psycopg.rows import dict_row

        return _ConnectionAdapter(psycopg.connect(self.database_url, row_factory=dict_row))

    def _init_db(self):
        statements = [
            """CREATE TABLE IF NOT EXISTS feedback_records (
                feedback_id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, task_id TEXT NOT NULL,
                session_id TEXT, candidate_id TEXT, report_id TEXT, resume_version_id TEXT,
                profile_version_id TEXT, feedback_type TEXT NOT NULL, rating INTEGER,
                comment_length INTEGER NOT NULL, correction_json JSONB NOT NULL,
                claim_ids_json JSONB NOT NULL, created_by TEXT NOT NULL,
                created_at TIMESTAMPTZ NOT NULL, source TEXT NOT NULL, metadata_json JSONB NOT NULL)""",
            "CREATE INDEX IF NOT EXISTS ix_feedback_task ON feedback_records(tenant_id, task_id)",
            """CREATE TABLE IF NOT EXISTS review_items (
                review_id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, review_type TEXT NOT NULL,
                task_id TEXT NOT NULL, candidate_id TEXT, report_id TEXT, feedback_id TEXT,
                claim_verification_status TEXT, priority TEXT NOT NULL, status TEXT NOT NULL,
                reason_codes_json JSONB NOT NULL, assigned_to TEXT, created_at TIMESTAMPTZ NOT NULL,
                decided_at TIMESTAMPTZ, decision_id TEXT, metadata_json JSONB NOT NULL)""",
            "CREATE INDEX IF NOT EXISTS ix_reviews_tenant_status ON review_items(tenant_id, status)",
            """CREATE TABLE IF NOT EXISTS human_decisions (
                decision_id TEXT PRIMARY KEY, review_id TEXT NOT NULL, tenant_id TEXT NOT NULL,
                decision TEXT NOT NULL, correction_json JSONB NOT NULL, reason_length INTEGER NOT NULL,
                promote_to_memory INTEGER NOT NULL, memory_candidate_type TEXT, expires_at TIMESTAMPTZ,
                supersedes_memory_id TEXT, created_by TEXT NOT NULL, created_at TIMESTAMPTZ NOT NULL,
                UNIQUE(tenant_id, review_id))""",
            """CREATE TABLE IF NOT EXISTS memory_candidates (
                memory_candidate_id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, memory_type TEXT NOT NULL,
                safe_content TEXT NOT NULL, source_feedback_id TEXT NOT NULL, source_decision_id TEXT NOT NULL,
                source_task_id TEXT NOT NULL, candidate_id TEXT, tags_json JSONB NOT NULL,
                importance DOUBLE PRECISION NOT NULL, provenance_json JSONB NOT NULL, status TEXT NOT NULL,
                expires_at TIMESTAMPTZ, supersedes_memory_id TEXT, created_at TIMESTAMPTZ NOT NULL,
                decided_at TIMESTAMPTZ, memory_id TEXT)""",
            """CREATE TABLE IF NOT EXISTS governed_memories (
                memory_id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, memory_type TEXT NOT NULL,
                safe_content TEXT NOT NULL, source_memory_candidate_id TEXT NOT NULL,
                source_feedback_id TEXT NOT NULL, source_decision_id TEXT NOT NULL,
                source_task_id TEXT NOT NULL, candidate_id TEXT, tags_json JSONB NOT NULL,
                importance DOUBLE PRECISION NOT NULL, version INTEGER NOT NULL, status TEXT NOT NULL,
                expires_at TIMESTAMPTZ, supersedes_memory_id TEXT, revoked_at TIMESTAMPTZ,
                created_at TIMESTAMPTZ NOT NULL, metadata_json JSONB NOT NULL,
                UNIQUE(tenant_id, version))""",
            "CREATE INDEX IF NOT EXISTS ix_memories_tenant_status ON governed_memories(tenant_id, status)",
        ]
        with self._connect() as conn:
            for statement in statements:
                conn.execute(statement)
