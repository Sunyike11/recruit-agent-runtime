import os
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient

from src.api.app import create_app
from src.api.dependencies import build_review_memory_store
from src.memory.postgres_review_store import ReviewMemoryPostgreSQLStore


DATABASE_URL = os.getenv("RECRUIT_TEST_DATABASE_URL", "")
pytestmark = pytest.mark.skipif(not DATABASE_URL, reason="RECRUIT_TEST_DATABASE_URL is not configured")


def _pending_memory_candidate(store, tenant, suffix):
    feedback = store.create_feedback(
        tenant_id=tenant,
        task_id=f"task_{suffix}",
        session_id=f"session_{suffix}",
        feedback_type="correction",
        rating=2,
        comment="human supplied correction",
        correction={"publication_status": "under_review"},
        claim_ids=[f"claim_{suffix}"],
        candidate_id=f"candidate_{suffix}",
        report_id=f"report_{suffix}",
        metadata={"source": "postgres_contract", "nested": {"safe": True}},
    )
    review = store.create_review_from_feedback(feedback, request_review=True)
    assert review is not None
    decision, decided_review, candidate = store.decide_review(
        tenant_id=tenant,
        review_id=review.review_id,
        decision="correct",
        correction={"publication_status": "under_review"},
        reason="verified by a human reviewer",
        promote_to_memory=True,
        memory_candidate_type="matching_rule",
    )
    assert decision.promote_to_memory is True
    assert decided_review.status == "corrected"
    assert candidate is not None
    return feedback, review, candidate


def test_postgres_review_feedback_governed_memory_contract():
    store = ReviewMemoryPostgreSQLStore(DATABASE_URL)
    tenant = "pg_review_" + uuid.uuid4().hex[:10]
    feedback, review, candidate = _pending_memory_candidate(store, tenant, "one")

    loaded_feedback = store.list_feedback(tenant_id=tenant, task_id=feedback.task_id)[0]
    assert loaded_feedback.correction_payload == {"publication_status": "under_review"}
    assert loaded_feedback.claim_ids == ["claim_one"]
    assert loaded_feedback.metadata["nested"] == {"safe": True}
    assert store.get_review(tenant_id=tenant, review_id=review.review_id).status == "corrected"
    assert store.get_memory_candidate(
        tenant_id=tenant, memory_candidate_id=candidate.memory_candidate_id
    ).status == "pending_review"

    memory = store.approve_memory_candidate(
        tenant_id=tenant, memory_candidate_id=candidate.memory_candidate_id
    )
    assert memory.status == "active"
    assert memory.version == 1
    assert store.get_memory(tenant_id=tenant, memory_id=memory.memory_id).tags == [
        "matching_rule",
        "correction",
    ]
    records = store.list_active_memory_records(tenant_id=tenant)
    assert [record.memory_id for record in records] == [memory.memory_id]

    metrics = store.metrics_summary(tenant_id=tenant)
    assert metrics["feedback_submitted_count"] == 1
    assert metrics["review_decision_count"] == 1
    assert metrics["memory_activation_count"] == 1

    with pytest.raises(KeyError, match="memory_not_found"):
        store.get_memory(tenant_id=tenant + "_other", memory_id=memory.memory_id)
    revoked = store.revoke_memory(tenant_id=tenant, memory_id=memory.memory_id)
    assert revoked.status == "revoked"
    assert store.list_active_memory_records(tenant_id=tenant) == []


def test_postgres_concurrent_memory_approval_allocates_unique_versions():
    store = ReviewMemoryPostgreSQLStore(DATABASE_URL)
    tenant = "pg_memory_version_" + uuid.uuid4().hex[:10]
    _, _, first = _pending_memory_candidate(store, tenant, "first")
    _, _, second = _pending_memory_candidate(store, tenant, "second")

    def approve(candidate_id):
        return store.approve_memory_candidate(tenant_id=tenant, memory_candidate_id=candidate_id)

    with ThreadPoolExecutor(max_workers=2) as executor:
        memories = list(executor.map(approve, [first.memory_candidate_id, second.memory_candidate_id]))

    assert sorted(memory.version for memory in memories) == [1, 2]
    assert len({memory.memory_id for memory in memories}) == 2


def test_review_memory_factory_and_fastapi_select_postgres_backend(tmp_path):
    store = build_review_memory_store(database_url=DATABASE_URL)
    assert isinstance(store, ReviewMemoryPostgreSQLStore)

    app = create_app(
        database_url=DATABASE_URL,
        db_path=str(tmp_path / "sqlite_fallback.sqlite3"),
        runtime_submitter=lambda request, tenant_id: None,
        worker_count=0,
    )
    with TestClient(app):
        assert isinstance(app.state.review_memory_store, ReviewMemoryPostgreSQLStore)
