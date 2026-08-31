import os
import uuid

import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.domain.candidate_management import ResumeEvidenceRecord
from src.domain.postgres_candidate_store import CandidatePostgreSQLStore


DATABASE_URL = os.getenv("RECRUIT_TEST_DATABASE_URL", "")
pytestmark = pytest.mark.skipif(not DATABASE_URL, reason="RECRUIT_TEST_DATABASE_URL is not configured")


def test_postgres_candidate_version_profile_evidence_and_index_contract():
    store = CandidatePostgreSQLStore(DATABASE_URL)
    tenant = "pg_candidate_" + uuid.uuid4().hex[:10]
    candidate = store.create_candidate(tenant_id=tenant, external_ref="external", metadata={"source": "test"})
    assert store.get_candidate(tenant_id=tenant, candidate_id=candidate.candidate_id).metadata == {"source": "test"}

    first, created = store.create_resume_version(
        tenant_id=tenant, candidate_id=candidate.candidate_id, content_hash="a" * 64,
        original_filename_safe="resume.txt", media_type="text/plain", file_size=12,
        storage_key="tenant/resume.txt",
    )
    duplicate, duplicate_created = store.create_resume_version(
        tenant_id=tenant, candidate_id=candidate.candidate_id, content_hash="a" * 64,
        original_filename_safe="resume.txt", media_type="text/plain", file_size=12,
        storage_key="tenant/resume.txt",
    )
    assert created is True and duplicate_created is False
    assert duplicate.resume_version_id == first.resume_version_id

    evidence = ResumeEvidenceRecord(
        evidence_id="evidence_" + uuid.uuid4().hex[:16], candidate_id=candidate.candidate_id,
        resume_version_id=first.resume_version_id, tenant_id=tenant, field_name="skills",
        evidence_type="skills", safe_summary="Python Redis PostgreSQL", source_locator="skills:1",
        provenance={"summary_only": True},
    )
    profile = store.save_profile_and_evidence(
        tenant_id=tenant, candidate_id=candidate.candidate_id, resume_version_id=first.resume_version_id,
        profile={"candidate_id": candidate.candidate_id, "skills": ["Python", "Redis"]}, evidence=[evidence],
    )
    store.upsert_index_document(
        tenant_id=tenant, candidate_id=candidate.candidate_id, resume_version_id=first.resume_version_id,
        profile_version_id=profile.profile_version_id,
        document={"skills": ["Python", "Redis"], "evidence_ids": [evidence.evidence_id]},
        search_text="Python Redis PostgreSQL",
    )
    store.update_resume_status(tenant_id=tenant, resume_version_id=first.resume_version_id, status="ready")
    store.activate_version(
        tenant_id=tenant, candidate_id=candidate.candidate_id, resume_version_id=first.resume_version_id,
        profile_version_id=profile.profile_version_id,
    )

    active = store.get_candidate(tenant_id=tenant, candidate_id=candidate.candidate_id)
    assert active.active_resume_version_id == first.resume_version_id
    assert store.get_profile(tenant_id=tenant, candidate_id=candidate.candidate_id).profile["skills"] == ["Python", "Redis"]
    assert store.list_evidence(tenant_id=tenant, candidate_id=candidate.candidate_id)[0].evidence_id == evidence.evidence_id
    assert store.search_index(tenant_id=tenant, query="Python Redis", top_k=5)[0]["candidate_id"] == candidate.candidate_id


def test_postgres_candidate_idempotency_contract():
    store = CandidatePostgreSQLStore(DATABASE_URL)
    tenant = "pg_idem_" + uuid.uuid4().hex[:10]
    created, object_id = store.remember_idempotency(
        tenant_id=tenant, key="candidate-create", fingerprint="fp", object_id="pending", object_type="candidate"
    )
    assert created is True and object_id == "pending"
    store.update_idempotency_object(tenant_id=tenant, key="candidate-create", object_id="candidate_1")
    created, object_id = store.remember_idempotency(
        tenant_id=tenant, key="candidate-create", fingerprint="fp", object_id="ignored", object_type="candidate"
    )
    assert created is False and object_id == "candidate_1"
    with pytest.raises(ValueError, match="idempotency_conflict"):
        store.remember_idempotency(
            tenant_id=tenant, key="candidate-create", fingerprint="other", object_id="x", object_type="candidate"
        )


def test_fastapi_routes_use_postgres_candidate_store(tmp_path):
    app = create_app(
        database_url=DATABASE_URL,
        db_path=str(tmp_path / "local_support.sqlite3"),
        runtime_submitter=lambda request, tenant_id: None,
        worker_count=0,
    )
    tenant = "pg_api_" + uuid.uuid4().hex[:10]
    headers = {"X-Tenant-ID": tenant, "Idempotency-Key": "candidate-create"}
    with TestClient(app) as client:
        response = client.post("/candidates", headers=headers, json={"external_ref": "api-test"})
        assert response.status_code == 200, response.text
        candidate_id = response.json()["candidate_id"]
        replay = client.post("/candidates", headers=headers, json={"external_ref": "api-test"})
        assert replay.status_code == 200
        assert replay.json()["candidate_id"] == candidate_id
        assert replay.json()["idempotency_replayed"] is True
        loaded = client.get(f"/candidates/{candidate_id}", headers={"X-Tenant-ID": tenant})
        assert loaded.status_code == 200
        assert loaded.json()["tenant_id"] == tenant
