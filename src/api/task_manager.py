import asyncio
import hashlib
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Mapping, Optional

from src.api.errors import IdempotencyConflict, QueueFull, TaskNotFound, TenantAccessDenied
from src.api.schemas import CreateMatchingTaskRequest
from src.api.task_queue import InMemoryTaskQueue, QueueDelivery, TaskQueue
from src.api.task_state import APITaskStateStore
from src.runtime.entry import RuntimeEntryResult
from src.runtime.inspect import RuntimeInspector


TERMINAL_STATUSES = {"completed", "completed_with_fallback", "failed", "cancelled"}


def utc_text() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class APITaskRecord:
    task_id: str
    session_id: str
    tenant_id: str
    idempotency_key: str
    request_fingerprint: str
    status: str = "queued"
    graph_mode: str = "skill"
    candidate_source: str = "direct"
    memory_mode: str = "off"
    task_type: str = "matching"
    created_at: str = field(default_factory=utc_text)
    started_at: str = ""
    completed_at: str = ""
    runtime_task_id: str = ""
    runtime_session_id: str = ""
    runtime_thread_id: str = ""
    result_summary: Dict[str, Any] = field(default_factory=dict)
    error_type: str = ""
    cancel_requested: bool = False
    queue_entered_at: float = field(default_factory=time.perf_counter)
    queue_started_at: float = 0.0
    completed_perf: float = 0.0


@dataclass
class IdempotencyEntry:
    task_id: str
    fingerprint: str


class AsyncTaskManager:
    def __init__(
        self,
        *,
        store: Any,
        runtime_submitter: Callable[[CreateMatchingTaskRequest, str], RuntimeEntryResult],
        ingestion_submitter: Optional[Callable[[Any, str], RuntimeEntryResult]] = None,
        worker_count: int = 2,
        queue_max_size: int = 20,
        task_timeout_seconds: float = 120.0,
        task_queue: Optional[TaskQueue] = None,
        task_state_store: Optional[APITaskStateStore] = None,
        start_workers: bool = True,
    ):
        self.store = store
        self.runtime_submitter = runtime_submitter
        self.ingestion_submitter = ingestion_submitter
        self.worker_count = int(worker_count)
        self.queue = task_queue or InMemoryTaskQueue(max_size=int(queue_max_size))
        self.task_state_store = task_state_store
        self.start_workers = bool(start_workers)
        self.task_timeout_seconds = float(task_timeout_seconds)
        self.tasks: Dict[str, APITaskRecord] = {}
        self.requests: Dict[str, CreateMatchingTaskRequest] = {}
        self.idempotency: Dict[tuple[str, str], IdempotencyEntry] = {}
        self.workers: List[asyncio.Task] = []
        self.executor = ThreadPoolExecutor(max_workers=max(1, self.worker_count))
        self.shutdown_requested = False
        self.metrics: Dict[str, Any] = {
            "request_count": 0,
            "request_error_count": 0,
            "task_created_count": 0,
            "task_success_count": 0,
            "task_failure_count": 0,
            "task_cancel_count": 0,
            "fallback_count": 0,
            "queue_wait_ms": [],
            "end_to_end_task_ms": [],
            "sse_first_event_ms": [],
            "mcp_tool_success_count": 0,
            "mcp_tool_failure_count": 0,
            "candidate_created_count": 0,
            "resume_upload_count": 0,
            "duplicate_upload_count": 0,
            "ingestion_success_count": 0,
            "ingestion_failure_count": 0,
            "ingestion_cancel_count": 0,
            "ingestion_end_to_end_ms": [],
            "parse_ms": [],
            "evidence_extract_ms": [],
            "index_ms": [],
            "active_version_switch_count": 0,
            "feedback_submitted_count": 0,
            "review_created_count": 0,
            "review_decision_count": 0,
            "memory_candidate_count": 0,
            "memory_activation_count": 0,
            "memory_rejection_count": 0,
            "memory_revocation_count": 0,
            "memory_context_usage_count": 0,
            "memory_eligible_count": 0,
            "memory_denied_count": 0,
        }

    async def start(self) -> None:
        self.shutdown_requested = False
        await self.queue.start()
        await self._restore_recoverable_tasks()
        self.workers = (
            [asyncio.create_task(self._worker(index)) for index in range(self.worker_count)]
            if self.start_workers
            else []
        )

    async def stop(self) -> None:
        self.shutdown_requested = True
        for worker in self.workers:
            worker.cancel()
        await asyncio.gather(*self.workers, return_exceptions=True)
        await self.queue.close()
        self.executor.shutdown(wait=False, cancel_futures=True)

    async def submit(self, tenant_id: str, idempotency_key: str, request: CreateMatchingTaskRequest) -> tuple[APITaskRecord, bool]:
        self.metrics["request_count"] += 1
        fingerprint = _fingerprint_request(request)
        idem_key = (tenant_id, idempotency_key)
        existing = self.idempotency.get(idem_key)
        if existing is None:
            existing = self._load_idempotency(tenant_id, idempotency_key)
        if existing:
            if existing.fingerprint != fingerprint:
                self.metrics["request_error_count"] += 1
                raise IdempotencyConflict("Idempotency key already used for a different request")
            return self.tasks[existing.task_id], True
        record = APITaskRecord(
            task_id=str(uuid.uuid4()),
            session_id=str(uuid.uuid4()),
            tenant_id=tenant_id,
            idempotency_key=idempotency_key,
            request_fingerprint=fingerprint,
            candidate_source=request.candidate_source,
            memory_mode=request.memory_mode,
        )
        self.tasks[record.task_id] = record
        self.requests[record.task_id] = request
        self.idempotency[idem_key] = IdempotencyEntry(record.task_id, fingerprint)
        try:
            self._create_persisted(record, request.model_dump(mode="json"))
        except Exception:
            replay = self._resolve_create_race(record, idem_key, fingerprint)
            if replay is not None:
                return replay, True
            raise
        if not await self.queue.enqueue(record.task_id):
            self.tasks.pop(record.task_id, None)
            self.requests.pop(record.task_id, None)
            self.idempotency.pop(idem_key, None)
            self._delete_persisted(record.task_id)
            self.metrics["request_error_count"] += 1
            raise QueueFull("Task queue is full")
        self.metrics["task_created_count"] += 1
        return record, False

    async def submit_ingestion(self, tenant_id: str, idempotency_key: str, request: Any) -> tuple[APITaskRecord, bool]:
        self.metrics["request_count"] += 1
        fingerprint = _fingerprint_ingestion_request(request)
        idem_key = (tenant_id, idempotency_key)
        existing = self.idempotency.get(idem_key)
        if existing is None:
            existing = self._load_idempotency(tenant_id, idempotency_key)
        if existing:
            if existing.fingerprint != fingerprint:
                self.metrics["request_error_count"] += 1
                raise IdempotencyConflict("Idempotency key already used for a different request")
            return self.tasks[existing.task_id], True
        record = APITaskRecord(
            task_id=str(uuid.uuid4()),
            session_id=str(uuid.uuid4()),
            tenant_id=tenant_id,
            idempotency_key=idempotency_key,
            request_fingerprint=fingerprint,
            candidate_source="managed",
            task_type="candidate_ingestion",
        )
        self.tasks[record.task_id] = record
        self.requests[record.task_id] = request
        self.idempotency[idem_key] = IdempotencyEntry(record.task_id, fingerprint)
        try:
            self._create_persisted(record, _request_payload(request))
        except Exception:
            replay = self._resolve_create_race(record, idem_key, fingerprint)
            if replay is not None:
                return replay, True
            raise
        if not await self.queue.enqueue(record.task_id):
            self.tasks.pop(record.task_id, None)
            self.requests.pop(record.task_id, None)
            self.idempotency.pop(idem_key, None)
            self._delete_persisted(record.task_id)
            self.metrics["request_error_count"] += 1
            raise QueueFull("Task queue is full")
        self.metrics["task_created_count"] += 1
        return record, False

    def get_task(self, tenant_id: str, task_id: str) -> APITaskRecord:
        record = self.tasks.get(task_id)
        if record is None and self.task_state_store is not None:
            loaded = self.task_state_store.get(task_id)
            if loaded is not None:
                record = self._hydrate(*loaded)
        if record is None:
            raise TaskNotFound("Task not found")
        if record.tenant_id != tenant_id:
            raise TenantAccessDenied("Tenant cannot access this task")
        return record

    def cancel(self, tenant_id: str, task_id: str) -> APITaskRecord:
        record = self.get_task(tenant_id, task_id)
        if record.status in TERMINAL_STATUSES:
            return record
        record.cancel_requested = True
        if record.status == "queued":
            record.status = "cancelled"
            record.completed_at = utc_text()
            self.metrics["task_cancel_count"] += 1
        elif record.status == "running":
            record.status = "cancel_requested"
        self._persist(record)
        return record

    def events_for_task(self, tenant_id: str, task_id: str, *, after_event_id: str = "", limit: int = 100) -> List[Dict[str, Any]]:
        record = self.get_task(tenant_id, task_id)
        events: List[Dict[str, Any]] = [
            {
                "event_id": f"api:{record.task_id}:queued",
                "event_type": "task_queued",
                "task_id": record.task_id,
                "session_id": record.session_id,
                "status": "queued",
                "summary_only": True,
            }
        ]
        if record.runtime_task_id:
            events.extend(RuntimeInspector().inspect_events(record.runtime_task_id, self.store))
        if record.status in TERMINAL_STATUSES:
            events.append(
                {
                    "event_id": f"api:{record.task_id}:terminal",
                    "event_type": f"task_{record.status}",
                    "task_id": record.task_id,
                    "session_id": record.session_id,
                    "status": record.status,
                    "summary_only": True,
                }
            )
        if after_event_id:
            ids = [event["event_id"] for event in events]
            if after_event_id in ids:
                events = events[ids.index(after_event_id) + 1 :]
        return events[: max(1, min(int(limit), 200))]

    def add_feedback(self, tenant_id: str, task_id: str, feedback_type: str, payload: Mapping[str, Any]) -> Dict[str, Any]:
        record = self.get_task(tenant_id, task_id)
        target_task_id = record.runtime_task_id or record.task_id
        if hasattr(self.store, "add_human_feedback") and record.runtime_task_id:
            feedback = self.store.add_human_feedback(target_task_id, feedback_type, dict(payload))
        else:
            feedback = {
                "feedback_id": str(uuid.uuid4()),
                "task_id": target_task_id,
                "feedback_type": feedback_type,
                "payload": dict(payload),
                "created_at": utc_text(),
            }
        return feedback

    def metrics_summary(self) -> Dict[str, Any]:
        return {
            "request_count": int(self.metrics["request_count"]),
            "request_error_count": int(self.metrics["request_error_count"]),
            "task_created_count": int(self.metrics["task_created_count"]),
            "task_success_count": int(self.metrics["task_success_count"]),
            "task_failure_count": int(self.metrics["task_failure_count"]),
            "task_cancel_count": int(self.metrics["task_cancel_count"]),
            "queue_depth": self.queue.qsize(),
            "queue_wait_ms": _latency_summary(self.metrics["queue_wait_ms"]),
            "end_to_end_task_ms": _latency_summary(self.metrics["end_to_end_task_ms"]),
            "sse_first_event_ms": _latency_summary(self.metrics["sse_first_event_ms"]),
            "fallback_count": int(self.metrics["fallback_count"]),
            "mcp_tool_success_count": int(self.metrics["mcp_tool_success_count"]),
            "mcp_tool_failure_count": int(self.metrics["mcp_tool_failure_count"]),
            "candidate_created_count": int(self.metrics["candidate_created_count"]),
            "resume_upload_count": int(self.metrics["resume_upload_count"]),
            "duplicate_upload_count": int(self.metrics["duplicate_upload_count"]),
            "ingestion_success_count": int(self.metrics["ingestion_success_count"]),
            "ingestion_failure_count": int(self.metrics["ingestion_failure_count"]),
            "ingestion_cancel_count": int(self.metrics["ingestion_cancel_count"]),
            "ingestion_end_to_end_ms": _latency_summary(self.metrics["ingestion_end_to_end_ms"]),
            "parse_ms": _latency_summary(self.metrics["parse_ms"]),
            "evidence_extract_ms": _latency_summary(self.metrics["evidence_extract_ms"]),
            "index_ms": _latency_summary(self.metrics["index_ms"]),
            "active_version_switch_count": int(self.metrics["active_version_switch_count"]),
            "feedback_submitted_count": int(self.metrics.get("feedback_submitted_count", 0)),
            "review_created_count": int(self.metrics.get("review_created_count", 0)),
            "review_decision_count": int(self.metrics.get("review_decision_count", 0)),
            "human_intervention_rate": _intervention_rate(
                int(self.metrics.get("feedback_submitted_count", 0)),
                int(self.metrics.get("review_decision_count", 0)),
                int(self.metrics["task_success_count"]) + int(self.metrics["task_failure_count"]),
            ),
            "memory_candidate_count": int(self.metrics.get("memory_candidate_count", 0)),
            "memory_activation_count": int(self.metrics.get("memory_activation_count", 0)),
            "memory_rejection_count": int(self.metrics.get("memory_rejection_count", 0)),
            "memory_revocation_count": int(self.metrics.get("memory_revocation_count", 0)),
            "memory_context_usage_rate": _intervention_rate(
                int(self.metrics.get("memory_context_usage_count", 0)),
                int(self.metrics["task_success_count"]) + int(self.metrics["task_failure_count"]),
                0,
            ),
            "memory_eligible_count": int(self.metrics.get("memory_eligible_count", 0)),
            "memory_denied_count": int(self.metrics.get("memory_denied_count", 0)),
            "summary_only": True,
        }

    async def _worker(self, worker_index: int) -> None:
        while not self.shutdown_requested:
            delivery = await self.queue.reserve(f"python-{worker_index}")
            try:
                await self._run_task(delivery.task_id, worker_index)
                await self.queue.ack(delivery)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                await self.queue.reject(delivery, error_type=type(exc).__name__, retryable=True)

    async def _run_task(self, task_id: str, worker_index: int) -> None:
        record = self.tasks.get(task_id)
        request = self.requests.get(task_id)
        if record is None or request is None:
            return
        if record.cancel_requested or record.status == "cancelled":
            record.status = "cancelled"
            record.completed_at = utc_text()
            return
        if self.task_state_store is not None and not self.task_state_store.claim(task_id):
            return
        record.status = "running"
        record.started_at = utc_text()
        record.queue_started_at = time.perf_counter()
        self._persist(record)
        self.metrics["queue_wait_ms"].append((record.queue_started_at - record.queue_entered_at) * 1000)
        loop = asyncio.get_running_loop()
        try:
            submitter = self.ingestion_submitter if record.task_type == "candidate_ingestion" else self.runtime_submitter
            if submitter is None:
                raise RuntimeError("submitter_missing")
            result = await asyncio.wait_for(
                loop.run_in_executor(self.executor, submitter, request, record.tenant_id),
                timeout=self.task_timeout_seconds,
            )
            record.runtime_task_id = result.task_id
            record.runtime_session_id = result.session_id
            record.runtime_thread_id = result.thread_id
            record.result_summary = dict(result.output_summary or {})
            final_status = result.status if result.status in {"completed_with_fallback", "failed"} else result.task_status
            if str(final_status) in {"completed", "ok"}:
                record.status = "completed"
                self.metrics["task_success_count"] += 1
                if record.task_type == "candidate_ingestion":
                    self.metrics["ingestion_success_count"] += 1
            elif str(final_status) == "completed_with_fallback":
                record.status = "completed_with_fallback"
                self.metrics["task_success_count"] += 1
            else:
                record.status = "failed"
                self.metrics["task_failure_count"] += 1
                if record.task_type == "candidate_ingestion":
                    self.metrics["ingestion_failure_count"] += 1
            if record.result_summary.get("fallback_succeeded"):
                self.metrics["fallback_count"] += 1
            self.metrics["mcp_tool_success_count"] += int(record.result_summary.get("tool_success_count") or 0)
            if record.result_summary.get("memory_context_provided"):
                self.metrics["memory_context_usage_count"] += 1
            self.metrics["memory_eligible_count"] += int(record.result_summary.get("memory_context_eligible_count") or 0)
            self.metrics["memory_denied_count"] += int(record.result_summary.get("memory_context_denied_count") or 0)
            if record.task_type == "candidate_ingestion":
                self.metrics["resume_upload_count"] += 1
                self.metrics["parse_ms"].append(float(record.result_summary.get("parse_duration_ms") or 0))
                self.metrics["evidence_extract_ms"].append(float(record.result_summary.get("evidence_extract_duration_ms") or 0))
                self.metrics["index_ms"].append(float(record.result_summary.get("index_duration_ms") or 0))
                if record.result_summary.get("active_version_switched"):
                    self.metrics["active_version_switch_count"] += 1
        except asyncio.TimeoutError:
            record.status = "failed"
            record.error_type = "TaskTimeout"
            self.metrics["task_failure_count"] += 1
            if record.task_type == "candidate_ingestion":
                self.metrics["ingestion_failure_count"] += 1
        except Exception as exc:
            record.status = "failed"
            record.error_type = type(exc).__name__
            self.metrics["task_failure_count"] += 1
            if record.task_type == "candidate_ingestion":
                self.metrics["ingestion_failure_count"] += 1
        finally:
            record.completed_at = utc_text()
            record.completed_perf = time.perf_counter()
            self.metrics["end_to_end_task_ms"].append((record.completed_perf - record.queue_entered_at) * 1000)
            if record.task_type == "candidate_ingestion":
                self.metrics["ingestion_end_to_end_ms"].append((record.completed_perf - record.queue_entered_at) * 1000)
            self._persist(record)

    async def execute_external(self, task_id: str, worker_id: str) -> tuple[APITaskRecord, bool]:
        """Execute one task claimed through the external Go dispatcher."""
        record = self.tasks.get(task_id)
        if record is None and self.task_state_store is not None:
            loaded = self.task_state_store.get(task_id)
            if loaded is not None:
                record = self._hydrate(*loaded)
        if record is None:
            raise TaskNotFound("Task not found")
        before = record.status
        await self._run_task(task_id, -1)
        return record, before == "queued" and record.status != "queued"

    async def _restore_recoverable_tasks(self) -> None:
        if self.task_state_store is None:
            return
        for record_data, request_data in self.task_state_store.list_recoverable():
            record = self._hydrate(record_data, request_data)
            if record.status == "cancel_requested":
                record.cancel_requested = True
            elif record.status == "running":
                record.status = "queued"
                self._persist(record)
            await self.queue.enqueue(record.task_id, attempt=2)

    def _hydrate(self, record_data: Mapping[str, Any], request_data: Mapping[str, Any]) -> APITaskRecord:
        allowed = APITaskRecord.__dataclass_fields__.keys()
        record = APITaskRecord(**{key: value for key, value in record_data.items() if key in allowed})
        if record.task_type == "matching":
            request = CreateMatchingTaskRequest.model_validate(request_data)
        else:
            request = type("RecoveredIngestionRequest", (), dict(request_data))()
        self.tasks[record.task_id] = record
        self.requests[record.task_id] = request
        self.idempotency[(record.tenant_id, record.idempotency_key)] = IdempotencyEntry(
            record.task_id, record.request_fingerprint
        )
        return record

    def _load_idempotency(self, tenant_id: str, key: str) -> Optional[IdempotencyEntry]:
        if self.task_state_store is None:
            return None
        loaded = self.task_state_store.find_idempotency(tenant_id, key)
        if loaded is None:
            return None
        record = self._hydrate(*loaded)
        return IdempotencyEntry(record.task_id, record.request_fingerprint)

    def _create_persisted(self, record: APITaskRecord, request_payload: Mapping[str, Any]) -> None:
        if self.task_state_store is not None:
            self.task_state_store.create(asdict(record), request_payload)

    def _persist(self, record: APITaskRecord) -> None:
        if self.task_state_store is not None:
            self.task_state_store.update(asdict(record))

    def _delete_persisted(self, task_id: str) -> None:
        if self.task_state_store is not None:
            self.task_state_store.delete(task_id)

    def _resolve_create_race(
        self, record: APITaskRecord, idem_key: tuple[str, str], fingerprint: str
    ) -> Optional[APITaskRecord]:
        self.tasks.pop(record.task_id, None)
        self.requests.pop(record.task_id, None)
        self.idempotency.pop(idem_key, None)
        existing = self._load_idempotency(*idem_key)
        if existing is None:
            return None
        if existing.fingerprint != fingerprint:
            raise IdempotencyConflict("Idempotency key already used for a different request")
        return self.tasks[existing.task_id]


def _fingerprint_request(request: CreateMatchingTaskRequest) -> str:
    canonical = "|".join(
        [
            str(len(request.jd_text or "")),
            hashlib.sha256((request.jd_text or "").strip().encode("utf-8")).hexdigest(),
            request.candidate_source,
            request.memory_mode,
            "1" if request.allow_legacy_fallback else "0",
            ",".join(sorted(str(key) for key in request.metadata.keys())),
        ]
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _fingerprint_ingestion_request(request: Any) -> str:
    canonical = "|".join(
        [
            str(getattr(request, "candidate_id", "")),
            str(getattr(request, "resume_version_id", "")),
            str(getattr(request, "content_hash", "")),
            str(getattr(request, "file_size", "")),
        ]
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _request_payload(request: Any) -> Dict[str, Any]:
    if hasattr(request, "model_dump"):
        return dict(request.model_dump(mode="json"))
    return {key: value for key, value in vars(request).items() if isinstance(value, (str, int, float, bool, type(None)))}


def _latency_summary(values: List[float]) -> Dict[str, Any]:
    if not values:
        return {"count": 0, "p50": 0.0, "p95": 0.0, "mean": 0.0, "summary_only": True}
    ordered = sorted(float(value) for value in values)
    p50 = ordered[len(ordered) // 2]
    p95 = ordered[min(len(ordered) - 1, int(len(ordered) * 0.95))]
    return {
        "count": len(ordered),
        "p50": round(p50, 3),
        "p95": round(p95, 3),
        "mean": round(sum(ordered) / len(ordered), 3),
        "summary_only": True,
    }


def _intervention_rate(primary: int, secondary: int, denominator: int) -> float:
    den = max(1, int(denominator or 0))
    return round((int(primary or 0) + int(secondary or 0)) / den, 6)
