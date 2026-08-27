import asyncio
from dataclasses import asdict

from src.api.schemas import CreateMatchingTaskRequest
from src.api.task_manager import APITaskRecord, AsyncTaskManager
from src.api.task_queue import InMemoryTaskQueue


class FakeStateStore:
    def __init__(self, recoverable=None):
        self.rows = {}
        self.recoverable = list(recoverable or [])
        self.updates = []
        self.claimed = set()

    def create(self, record, request_payload):
        self.rows[record["task_id"]] = (dict(record), dict(request_payload))

    def update(self, record):
        self.updates.append(dict(record))
        request = self.rows.get(record["task_id"], ({}, {}))[1]
        self.rows[record["task_id"]] = (dict(record), request)

    def get(self, task_id):
        return self.rows.get(task_id)

    def find_idempotency(self, tenant_id, key):
        return next((row for row in self.rows.values() if row[0]["tenant_id"] == tenant_id and row[0]["idempotency_key"] == key), None)

    def list_recoverable(self):
        return list(self.recoverable)

    def delete(self, task_id):
        self.rows.pop(task_id, None)

    def claim(self, task_id):
        if task_id in self.claimed:
            return False
        row = self.rows.get(task_id)
        if row is None or row[0]["status"] != "queued":
            return False
        self.claimed.add(task_id)
        row[0]["status"] = "running"
        return True


def _manager(state, queue=None, worker_count=0):
    return AsyncTaskManager(
        store=object(),
        runtime_submitter=lambda request, tenant: None,
        worker_count=worker_count,
        task_queue=queue or InMemoryTaskQueue(max_size=20),
        task_state_store=state,
    )


def test_submit_persists_versioned_matching_request():
    async def scenario():
        state = FakeStateStore()
        manager = _manager(state)
        await manager.start()
        request = CreateMatchingTaskRequest(jd_text="Python engineer")
        record, replayed = await manager.submit("tenant_a", "idem-1", request)
        persisted_record, persisted_request = state.rows[record.task_id]
        assert replayed is False
        assert persisted_record["status"] == "queued"
        assert persisted_request["jd_text"] == "Python engineer"
        await manager.stop()

    asyncio.run(scenario())


def test_restart_restores_running_task_as_queued_and_reenqueues():
    async def scenario():
        record = APITaskRecord(
            task_id="a4a201d5-aee5-4c2e-a232-6f2bd8842580",
            session_id="131b8270-5727-4169-a441-d75190961656",
            tenant_id="tenant_a",
            idempotency_key="idem-2",
            request_fingerprint="fingerprint",
            status="running",
        )
        request = CreateMatchingTaskRequest(jd_text="RAG engineer").model_dump(mode="json")
        state = FakeStateStore(recoverable=[(asdict(record), request)])
        state.rows[record.task_id] = (asdict(record), request)
        queue = InMemoryTaskQueue(max_size=20)
        manager = _manager(state, queue=queue)
        await manager.start()
        restored = manager.get_task("tenant_a", record.task_id)
        assert restored.status == "queued"
        assert queue.qsize() == 1
        assert state.updates[-1]["status"] == "queued"
        await manager.stop()

    asyncio.run(scenario())


def test_idempotency_replay_loads_task_from_durable_state():
    async def scenario():
        request = CreateMatchingTaskRequest(jd_text="Agent engineer")
        record = APITaskRecord(
            task_id="3d8fd95d-e158-4872-aab1-0445c752e208",
            session_id="105b163d-c742-44f5-a061-76ff9277c988",
            tenant_id="tenant_a",
            idempotency_key="idem-3",
            request_fingerprint="placeholder",
        )
        from src.api.task_manager import _fingerprint_request
        record.request_fingerprint = _fingerprint_request(request)
        state = FakeStateStore()
        state.rows[record.task_id] = (asdict(record), request.model_dump(mode="json"))
        manager = _manager(state)
        await manager.start()
        replayed_record, replayed = await manager.submit("tenant_a", "idem-3", request)
        assert replayed is True
        assert replayed_record.task_id == record.task_id
        await manager.stop()

    asyncio.run(scenario())


def test_durable_claim_allows_only_one_execution():
    state = FakeStateStore()
    record = APITaskRecord(
        task_id="9f1d8d18-e6a5-4997-a83a-7c146746f409",
        session_id="67e9d841-c335-45f7-a110-519d6b19524e",
        tenant_id="tenant_a",
        idempotency_key="idem-claim",
        request_fingerprint="fingerprint",
    )
    state.rows[record.task_id] = (asdict(record), {"jd_text": "Python"})
    assert state.claim(record.task_id) is True
    assert state.claim(record.task_id) is False
