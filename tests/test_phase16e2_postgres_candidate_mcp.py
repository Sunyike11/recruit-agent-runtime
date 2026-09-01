import os
import time
import uuid

import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.domain.candidate_management import ResumeEvidenceRecord
from src.domain.postgres_candidate_store import CandidatePostgreSQLStore
from src.mcp.candidate_client import CandidateMCPClient, CandidateMCPClientConfig
from src.mcp.candidate_provider import ManagedCandidateDataProvider


DATABASE_URL = os.getenv("RECRUIT_TEST_DATABASE_URL", "")
pytestmark = pytest.mark.skipif(not DATABASE_URL, reason="RECRUIT_TEST_DATABASE_URL is not configured")


def _seed():
    store = CandidatePostgreSQLStore(DATABASE_URL)
    tenant = "pg_mcp_" + uuid.uuid4().hex[:10]
    candidate = store.create_candidate(tenant_id=tenant)
    resume, _ = store.create_resume_version(
        tenant_id=tenant, candidate_id=candidate.candidate_id, content_hash=uuid.uuid4().hex * 2,
        original_filename_safe="resume.txt", media_type="text/plain", file_size=20,
        storage_key="smoke/resume.txt",
    )
    evidence = ResumeEvidenceRecord(
        evidence_id="evidence_" + uuid.uuid4().hex[:16], candidate_id=candidate.candidate_id,
        resume_version_id=resume.resume_version_id, tenant_id=tenant, field_name="skills",
        evidence_type="skills", safe_summary="Python Redis PostgreSQL LangGraph",
        source_locator="skills:1", provenance={"resume_version_id": resume.resume_version_id, "summary_only": True},
    )
    profile_data = {
        "candidate_id": candidate.candidate_id,
        "resume_version_id": resume.resume_version_id,
        "identity": {"display_name": "匿名候选人", "candidate_id": candidate.candidate_id},
        "skills": ["Python", "Redis", "PostgreSQL", "LangGraph"],
        "projects": [{"project_name": "Recruit Graph", "evidence_summary": "Go worker and Redis Streams"}],
        "experience": {"evidence_summaries": ["Agent runtime development"]},
        "education": {"evidence_summaries": ["Computer Science"]},
        "safety": {},
    }
    profile = store.save_profile_and_evidence(
        tenant_id=tenant, candidate_id=candidate.candidate_id, resume_version_id=resume.resume_version_id,
        profile=profile_data, evidence=[evidence],
    )
    store.upsert_index_document(
        tenant_id=tenant, candidate_id=candidate.candidate_id, resume_version_id=resume.resume_version_id,
        profile_version_id=profile.profile_version_id,
        document={"skills": profile_data["skills"], "projects": ["Recruit Graph"], "evidence_ids": [evidence.evidence_id]},
        search_text="Python Redis PostgreSQL LangGraph Go worker",
    )
    store.update_resume_status(tenant_id=tenant, resume_version_id=resume.resume_version_id, status="ready")
    store.activate_version(
        tenant_id=tenant, candidate_id=candidate.candidate_id, resume_version_id=resume.resume_version_id,
        profile_version_id=profile.profile_version_id,
    )
    return tenant, candidate.candidate_id, resume.resume_version_id


def test_managed_provider_reads_postgres_candidate_data():
    tenant, candidate_id, _ = _seed()
    provider = ManagedCandidateDataProvider(database_url=DATABASE_URL)
    result = provider.search_candidates(
        query="Python Redis", top_k=5, tenant_id=tenant, access_scope="managed_candidates"
    )
    assert result["results"][0]["candidate_id"] == candidate_id


def test_stdio_candidate_mcp_reads_postgres_without_url_in_process_args():
    tenant, candidate_id, resume_version_id = _seed()
    client = CandidateMCPClient(CandidateMCPClientConfig(provider_mode="managed", database_url=DATABASE_URL))
    search = client.call_tool("search_candidates", {
        "query": "PostgreSQL LangGraph", "top_k": 5, "tenant_id": tenant,
        "access_scope": "managed_candidates", "request_id": "pg-mcp-smoke",
    })
    assert search["results"][0]["candidate_id"] == candidate_id
    profile = client.call_tool("get_candidate_profile", {
        "candidate_id": candidate_id, "tenant_id": tenant, "access_scope": "managed_candidates",
    })
    assert profile["resume_version_id"] == resume_version_id
    evidence = client.call_tool("get_resume_evidence", {
        "candidate_id": candidate_id, "tenant_id": tenant, "access_scope": "managed_candidates",
    })
    assert evidence["evidence_count"] == 1


def test_upload_ingestion_postgres_then_stdio_mcp_search(tmp_path):
    tenant = "pg_upload_mcp_" + uuid.uuid4().hex[:8]
    app = create_app(
        database_url=DATABASE_URL,
        db_path=str(tmp_path / "support.sqlite3"),
        blob_root_dir=str(tmp_path / "blobs"),
        runtime_submitter=lambda request, tenant_id: None,
        worker_count=1,
        task_timeout_seconds=20,
    )
    with TestClient(app) as api:
        candidate = api.post(
            "/candidates",
            headers={"X-Tenant-ID": tenant, "Idempotency-Key": "candidate-1"},
            json={"external_ref": "postgres-mcp-e2e"},
        ).json()
        upload = api.post(
            f"/candidates/{candidate['candidate_id']}/resume-versions",
            headers={"X-Tenant-ID": tenant, "Idempotency-Key": "upload-1"},
            files={"file": ("resume.txt", "技能: Python Redis PostgreSQL LangGraph\n项目: Go Worker 招聘系统".encode(), "text/plain")},
        )
        assert upload.status_code == 202, upload.text
        task_id = upload.json()["ingestion_task_id"]
        deadline = time.time() + 20
        status = ""
        while time.time() < deadline:
            status = api.get(f"/tasks/{task_id}", headers={"X-Tenant-ID": tenant}).json()["status"]
            if status in {"completed", "failed", "cancelled"}:
                break
            time.sleep(0.05)
        assert status == "completed"

    client = CandidateMCPClient(CandidateMCPClientConfig(provider_mode="managed", database_url=DATABASE_URL))
    result = client.call_tool("search_candidates", {
        "query": "Python PostgreSQL LangGraph", "top_k": 5,
        "tenant_id": tenant, "access_scope": "managed_candidates",
    })
    assert result["results"][0]["candidate_id"] == candidate["candidate_id"]
