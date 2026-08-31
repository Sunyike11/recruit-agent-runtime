import json
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from src.domain.candidate_management import (
    CandidateProfileVersionRecord,
    CandidateRecord,
    RESUME_VERSION_STATUSES,
    ResumeEvidenceRecord,
    ResumeVersionRecord,
    _tokenize,
    new_public_id,
    utc_text,
)


def _value(value, default):
    return default if value is None else value


class CandidatePostgreSQLStore:
    """Normalized PostgreSQL candidate/version/evidence/index store."""

    def __init__(self, database_url: str, *, initialize: bool = True):
        self.database_url = database_url
        if initialize:
            self._init_db()

    def _connect(self):
        import psycopg
        from psycopg.rows import dict_row

        return psycopg.connect(self.database_url, row_factory=dict_row)

    def _init_db(self):
        statements = [
            """CREATE TABLE IF NOT EXISTS candidates (
                candidate_id TEXT PRIMARY KEY, tenant_id TEXT NOT NULL, external_ref TEXT,
                status TEXT NOT NULL, active_resume_version_id TEXT, active_profile_version_id TEXT,
                created_at TIMESTAMPTZ NOT NULL, updated_at TIMESTAMPTZ NOT NULL,
                metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb)""",
            "CREATE INDEX IF NOT EXISTS ix_candidates_tenant ON candidates(tenant_id)",
            """CREATE TABLE IF NOT EXISTS resume_versions (
                resume_version_id TEXT PRIMARY KEY, candidate_id TEXT NOT NULL, tenant_id TEXT NOT NULL,
                version_number INTEGER NOT NULL, content_hash TEXT NOT NULL, original_filename_safe TEXT NOT NULL,
                media_type TEXT NOT NULL, file_size INTEGER NOT NULL, storage_key TEXT NOT NULL, status TEXT NOT NULL,
                parser_version TEXT NOT NULL, profile_version TEXT NOT NULL, index_version TEXT NOT NULL,
                created_at TIMESTAMPTZ NOT NULL, ready_at TIMESTAMPTZ, supersedes_version_id TEXT,
                error_type TEXT, ingestion_task_id TEXT, metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
                UNIQUE(tenant_id, candidate_id, content_hash), UNIQUE(tenant_id, candidate_id, version_number))""",
            "CREATE INDEX IF NOT EXISTS ix_resume_versions_candidate ON resume_versions(tenant_id, candidate_id)",
            """CREATE TABLE IF NOT EXISTS candidate_profile_versions (
                profile_version_id TEXT PRIMARY KEY, candidate_id TEXT NOT NULL, resume_version_id TEXT NOT NULL,
                tenant_id TEXT NOT NULL, schema_version TEXT NOT NULL, profile_json JSONB NOT NULL,
                created_at TIMESTAMPTZ NOT NULL)""",
            """CREATE TABLE IF NOT EXISTS resume_evidence (
                evidence_id TEXT PRIMARY KEY, candidate_id TEXT NOT NULL, resume_version_id TEXT NOT NULL,
                tenant_id TEXT NOT NULL, field_name TEXT NOT NULL, evidence_type TEXT NOT NULL,
                safe_summary TEXT NOT NULL, source_locator TEXT NOT NULL, provenance_json JSONB NOT NULL,
                created_at TIMESTAMPTZ NOT NULL)""",
            """CREATE TABLE IF NOT EXISTS candidate_index (
                tenant_id TEXT NOT NULL, candidate_id TEXT NOT NULL, resume_version_id TEXT NOT NULL,
                profile_version_id TEXT NOT NULL, document_json JSONB NOT NULL, search_text TEXT NOT NULL,
                updated_at TIMESTAMPTZ NOT NULL, PRIMARY KEY(tenant_id, candidate_id))""",
            """CREATE TABLE IF NOT EXISTS candidate_idempotency (
                tenant_id TEXT NOT NULL, idempotency_key TEXT NOT NULL, fingerprint TEXT NOT NULL,
                object_id TEXT NOT NULL, object_type TEXT NOT NULL, created_at TIMESTAMPTZ NOT NULL,
                PRIMARY KEY(tenant_id, idempotency_key))""",
        ]
        with self._connect() as conn:
            for statement in statements:
                conn.execute(statement)

    @staticmethod
    def _candidate(row):
        return CandidateRecord(
            candidate_id=row["candidate_id"], tenant_id=row["tenant_id"], external_ref=row["external_ref"] or "",
            status=row["status"], active_resume_version_id=row["active_resume_version_id"] or "",
            active_profile_version_id=row["active_profile_version_id"] or "", created_at=row["created_at"].isoformat(),
            updated_at=row["updated_at"].isoformat(), metadata=dict(row["metadata_json"] or {}),
        )

    @staticmethod
    def _resume(row):
        return ResumeVersionRecord(
            resume_version_id=row["resume_version_id"], candidate_id=row["candidate_id"], tenant_id=row["tenant_id"],
            version_number=row["version_number"], content_hash=row["content_hash"],
            original_filename_safe=row["original_filename_safe"], media_type=row["media_type"], file_size=row["file_size"],
            storage_key=row["storage_key"], status=row["status"], parser_version=row["parser_version"],
            profile_version=row["profile_version"], index_version=row["index_version"],
            created_at=row["created_at"].isoformat(), ready_at=row["ready_at"].isoformat() if row["ready_at"] else "",
            supersedes_version_id=row["supersedes_version_id"] or "", error_type=row["error_type"] or "",
            ingestion_task_id=row["ingestion_task_id"] or "", metadata=dict(row["metadata_json"] or {}),
        )

    @staticmethod
    def _profile(row):
        return CandidateProfileVersionRecord(
            row["profile_version_id"], row["candidate_id"], row["resume_version_id"], row["tenant_id"],
            row["schema_version"], dict(row["profile_json"] or {}), row["created_at"].isoformat(),
        )

    @staticmethod
    def _evidence(row):
        return ResumeEvidenceRecord(
            row["evidence_id"], row["candidate_id"], row["resume_version_id"], row["tenant_id"],
            row["field_name"], row["evidence_type"], row["safe_summary"], row["source_locator"],
            dict(row["provenance_json"] or {}), row["created_at"].isoformat(),
        )

    def create_candidate(self, *, tenant_id: str, external_ref: str = "", metadata=None):
        item = CandidateRecord(new_public_id("candidate"), tenant_id, str(external_ref or "")[:120], metadata=dict(metadata or {}))
        with self._connect() as conn:
            conn.execute("""INSERT INTO candidates VALUES
                (%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb)""",
                (item.candidate_id, item.tenant_id, item.external_ref, item.status, "", "",
                 item.created_at, item.updated_at, json.dumps(item.metadata)))
        return item

    def get_candidate(self, *, tenant_id: str, candidate_id: str):
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM candidates WHERE tenant_id=%s AND candidate_id=%s", (tenant_id, candidate_id)).fetchone()
        if row is None: raise KeyError("candidate_not_found")
        return self._candidate(row)

    def create_resume_version(self, *, tenant_id: str, candidate_id: str, content_hash: str,
                              original_filename_safe: str, media_type: str, file_size: int,
                              storage_key: str, metadata=None):
        with self._connect() as conn:
            candidate = conn.execute("SELECT candidate_id FROM candidates WHERE tenant_id=%s AND candidate_id=%s FOR UPDATE", (tenant_id, candidate_id)).fetchone()
            if candidate is None:
                raise KeyError("candidate_not_found")
            existing = conn.execute("SELECT * FROM resume_versions WHERE tenant_id=%s AND candidate_id=%s AND content_hash=%s",
                                    (tenant_id, candidate_id, content_hash)).fetchone()
            if existing: return self._resume(existing), False
            latest = conn.execute("SELECT resume_version_id,version_number FROM resume_versions WHERE tenant_id=%s AND candidate_id=%s ORDER BY version_number DESC LIMIT 1",
                                  (tenant_id, candidate_id)).fetchone()
            item = ResumeVersionRecord(
                new_public_id("resume_version"), candidate_id, tenant_id,
                int(latest["version_number"]) + 1 if latest else 1, content_hash, original_filename_safe,
                media_type, int(file_size), storage_key, supersedes_version_id=latest["resume_version_id"] if latest else "",
                metadata=dict(metadata or {}),
            )
            conn.execute("""INSERT INTO resume_versions VALUES
                (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,NULL,%s,%s,%s,%s::jsonb)""",
                (item.resume_version_id,item.candidate_id,item.tenant_id,item.version_number,item.content_hash,
                 item.original_filename_safe,item.media_type,item.file_size,item.storage_key,item.status,item.parser_version,
                 item.profile_version,item.index_version,item.created_at,item.supersedes_version_id,"","",json.dumps(item.metadata)))
        return item, True

    def get_resume_version(self, *, tenant_id: str, candidate_id: str, resume_version_id: str):
        with self._connect() as conn:
            row=conn.execute("SELECT * FROM resume_versions WHERE tenant_id=%s AND candidate_id=%s AND resume_version_id=%s",(tenant_id,candidate_id,resume_version_id)).fetchone()
        if row is None: raise KeyError("resume_version_not_found")
        return self._resume(row)

    def list_resume_versions(self, *, tenant_id: str, candidate_id: str, limit=50, offset=0):
        self.get_candidate(tenant_id=tenant_id,candidate_id=candidate_id)
        with self._connect() as conn:
            rows=conn.execute("SELECT * FROM resume_versions WHERE tenant_id=%s AND candidate_id=%s ORDER BY version_number DESC LIMIT %s OFFSET %s",(tenant_id,candidate_id,int(limit),int(offset))).fetchall()
        return [self._resume(row) for row in rows]

    def update_resume_status(self, *, tenant_id: str, resume_version_id: str, status: str, error_type="", ingestion_task_id=""):
        if status not in RESUME_VERSION_STATUSES: raise ValueError("invalid_resume_status")
        ready=utc_text() if status == "ready" else None
        with self._connect() as conn:
            conn.execute("""UPDATE resume_versions SET status=%s,error_type=%s,
                ingestion_task_id=COALESCE(NULLIF(%s,''),ingestion_task_id),ready_at=COALESCE(%s,ready_at)
                WHERE tenant_id=%s AND resume_version_id=%s""",(status,error_type,ingestion_task_id,ready,tenant_id,resume_version_id))

    def save_profile_and_evidence(self, *, tenant_id: str, candidate_id: str, resume_version_id: str, profile, evidence):
        item=CandidateProfileVersionRecord(new_public_id("profile_version"),candidate_id,resume_version_id,tenant_id,profile=dict(profile))
        with self._connect() as conn:
            conn.execute("INSERT INTO candidate_profile_versions VALUES (%s,%s,%s,%s,%s,%s::jsonb,%s)",(item.profile_version_id,candidate_id,resume_version_id,tenant_id,item.schema_version,json.dumps(item.profile),item.created_at))
            conn.execute("DELETE FROM resume_evidence WHERE tenant_id=%s AND resume_version_id=%s",(tenant_id,resume_version_id))
            for ev in evidence:
                conn.execute("INSERT INTO resume_evidence VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s::jsonb,%s)",(ev.evidence_id,ev.candidate_id,ev.resume_version_id,ev.tenant_id,ev.field_name,ev.evidence_type,ev.safe_summary,ev.source_locator,json.dumps(ev.provenance),ev.created_at))
        return item

    def activate_version(self, *, tenant_id: str, candidate_id: str, resume_version_id: str, profile_version_id: str):
        with self._connect() as conn:
            conn.execute("UPDATE candidates SET active_resume_version_id=%s,active_profile_version_id=%s,updated_at=%s WHERE tenant_id=%s AND candidate_id=%s",(resume_version_id,profile_version_id,utc_text(),tenant_id,candidate_id))

    def get_profile(self, *, tenant_id: str, candidate_id: str, profile_version_id="", resume_version_id=""):
        if not profile_version_id and not resume_version_id:
            profile_version_id=self.get_candidate(tenant_id=tenant_id,candidate_id=candidate_id).active_profile_version_id
        query="SELECT * FROM candidate_profile_versions WHERE tenant_id=%s AND candidate_id=%s"
        args=[tenant_id,candidate_id]
        if profile_version_id: query+=" AND profile_version_id=%s"; args.append(profile_version_id)
        elif resume_version_id: query+=" AND resume_version_id=%s"; args.append(resume_version_id)
        with self._connect() as conn: row=conn.execute(query+" ORDER BY created_at DESC LIMIT 1",args).fetchone()
        if row is None: raise KeyError("profile_not_found")
        return self._profile(row)

    def list_evidence(self, *, tenant_id: str, candidate_id: str, resume_version_id="", evidence_ids=None, field_names=None, limit=20):
        if not resume_version_id: resume_version_id=self.get_candidate(tenant_id=tenant_id,candidate_id=candidate_id).active_resume_version_id
        clauses=["tenant_id=%s","candidate_id=%s","resume_version_id=%s"]; args=[tenant_id,candidate_id,resume_version_id]
        if evidence_ids: clauses.append("evidence_id=ANY(%s)"); args.append(list(evidence_ids))
        if field_names: clauses.append("field_name=ANY(%s)"); args.append(list(field_names))
        args.append(int(limit))
        with self._connect() as conn: rows=conn.execute("SELECT * FROM resume_evidence WHERE "+" AND ".join(clauses)+" ORDER BY created_at,evidence_id LIMIT %s",args).fetchall()
        return [self._evidence(row) for row in rows]

    def upsert_index_document(self, *, tenant_id: str, candidate_id: str, resume_version_id: str, profile_version_id: str, document, search_text: str):
        with self._connect() as conn:
            conn.execute("""INSERT INTO candidate_index VALUES (%s,%s,%s,%s,%s::jsonb,%s,%s)
                ON CONFLICT(tenant_id,candidate_id) DO UPDATE SET resume_version_id=excluded.resume_version_id,
                profile_version_id=excluded.profile_version_id,document_json=excluded.document_json,
                search_text=excluded.search_text,updated_at=excluded.updated_at""",(tenant_id,candidate_id,resume_version_id,profile_version_id,json.dumps(dict(document)),search_text,utc_text()))

    def search_index(self, *, tenant_id: str, query: str, top_k: int, excluded_candidate_ids=None):
        terms=_tokenize(query); excluded=set(excluded_candidate_ids or [])
        with self._connect() as conn: rows=conn.execute("SELECT * FROM candidate_index WHERE tenant_id=%s ORDER BY updated_at DESC",(tenant_id,)).fetchall()
        scored=[]
        for row in rows:
            if row["candidate_id"] in excluded: continue
            score=sum(1 for term in terms if term in row["search_text"].lower())+0.01
            scored.append((score,row["candidate_id"],row))
        scored.sort(key=lambda x:(-x[0],x[1]))
        return [{"candidate_id":cid,"rank":rank,"retrieval_score":round(float(score),6),"resume_version_id":row["resume_version_id"],"profile_version_id":row["profile_version_id"],"document":dict(row["document_json"]),"summary_only":True} for rank,(score,cid,row) in enumerate(scored[:top_k],1)]

    def remember_idempotency(self, *, tenant_id: str, key: str, fingerprint: str, object_id: str, object_type: str):
        with self._connect() as conn:
            row=conn.execute("SELECT fingerprint,object_id FROM candidate_idempotency WHERE tenant_id=%s AND idempotency_key=%s FOR UPDATE",(tenant_id,key)).fetchone()
            if row:
                if row["fingerprint"] != fingerprint: raise ValueError("idempotency_conflict")
                return False,row["object_id"]
            conn.execute("INSERT INTO candidate_idempotency VALUES (%s,%s,%s,%s,%s,%s)",(tenant_id,key,fingerprint,object_id,object_type,utc_text()))
        return True,object_id

    def update_idempotency_object(self, *, tenant_id: str, key: str, object_id: str):
        with self._connect() as conn:
            conn.execute("UPDATE candidate_idempotency SET object_id=%s WHERE tenant_id=%s AND idempotency_key=%s",(object_id,tenant_id,key))
