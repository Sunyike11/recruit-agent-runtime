import asyncio
from dataclasses import dataclass
from typing import Any, Dict, Optional, Protocol


@dataclass(frozen=True)
class QueueDelivery:
    message_id: str
    task_id: str
    attempt: int = 1


class TaskQueue(Protocol):
    async def start(self) -> None: ...
    async def close(self) -> None: ...
    async def enqueue(self, task_id: str, *, attempt: int = 1) -> bool: ...
    async def reserve(self, consumer: str) -> QueueDelivery: ...
    async def ack(self, delivery: QueueDelivery) -> None: ...
    async def reject(self, delivery: QueueDelivery, *, error_type: str, retryable: bool) -> None: ...
    def qsize(self) -> int: ...


class InMemoryTaskQueue:
    def __init__(self, max_size: int = 20):
        self._queue: asyncio.Queue[QueueDelivery] = asyncio.Queue(maxsize=max_size)
        self._sequence = 0

    async def start(self) -> None:
        return None

    async def close(self) -> None:
        return None

    async def enqueue(self, task_id: str, *, attempt: int = 1) -> bool:
        if self._queue.full():
            return False
        self._sequence += 1
        await self._queue.put(QueueDelivery(f"memory-{self._sequence}", task_id, attempt))
        return True

    async def reserve(self, consumer: str) -> QueueDelivery:
        return await self._queue.get()

    async def ack(self, delivery: QueueDelivery) -> None:
        self._queue.task_done()

    async def reject(self, delivery: QueueDelivery, *, error_type: str, retryable: bool) -> None:
        self._queue.task_done()
        if retryable:
            await self.enqueue(delivery.task_id, attempt=delivery.attempt + 1)

    def qsize(self) -> int:
        return self._queue.qsize()


class RedisDependencyError(RuntimeError):
    pass


class RedisStreamsTaskQueue:
    """Redis Streams transport with consumer-group ACK, retry and DLQ streams."""

    def __init__(
        self,
        redis_url: str,
        *,
        stream: str = "recruit:tasks",
        group: str = "recruit-workers",
        max_size: int = 1000,
        block_ms: int = 1000,
        max_attempts: int = 3,
        reclaim_idle_ms: int = 180_000,
        client: Any = None,
    ):
        self.redis_url = redis_url
        self.stream = stream
        self.group = group
        self.retry_stream = f"{stream}:retry"
        self.dlq_stream = f"{stream}:dlq"
        self.max_size = int(max_size)
        self.block_ms = int(block_ms)
        self.max_attempts = int(max_attempts)
        self.reclaim_idle_ms = int(reclaim_idle_ms)
        self._client = client
        self._last_depth = 0

    async def start(self) -> None:
        if self._client is None:
            try:
                from redis.asyncio import Redis
            except ImportError as exc:
                raise RedisDependencyError("Redis queue requires redis>=5") from exc
            self._client = Redis.from_url(self.redis_url, decode_responses=True)
        try:
            await self._client.xgroup_create(self.stream, self.group, id="0", mkstream=True)
        except Exception as exc:
            if "BUSYGROUP" not in str(exc):
                raise
        self._last_depth = int(await self._client.xlen(self.stream))

    async def close(self) -> None:
        if self._client is not None and hasattr(self._client, "aclose"):
            await self._client.aclose()

    async def enqueue(self, task_id: str, *, attempt: int = 1) -> bool:
        depth = int(await self._client.xlen(self.stream))
        self._last_depth = depth
        if depth >= self.max_size:
            return False
        await self._client.xadd(
            self.stream,
            {"task_id": task_id, "attempt": str(attempt), "schema_version": "1"},
        )
        self._last_depth = depth + 1
        return True

    async def reserve(self, consumer: str) -> QueueDelivery:
        while True:
            claimed = await self._client.xautoclaim(
                self.stream, self.group, consumer, self.reclaim_idle_ms, "0-0", count=1
            )
            claimed_messages = claimed[1] if claimed and len(claimed) > 1 else []
            if claimed_messages:
                message_id, fields = claimed_messages[0]
                return QueueDelivery(str(message_id), str(fields["task_id"]), int(fields.get("attempt", 1)))
            response = await self._client.xreadgroup(
                self.group, consumer, {self.stream: ">"}, count=1, block=self.block_ms
            )
            if not response:
                continue
            _, messages = response[0]
            message_id, fields = messages[0]
            return QueueDelivery(str(message_id), str(fields["task_id"]), int(fields.get("attempt", 1)))

    async def ack(self, delivery: QueueDelivery) -> None:
        await self._client.xack(self.stream, self.group, delivery.message_id)
        await self._client.xdel(self.stream, delivery.message_id)
        self._last_depth = max(0, self._last_depth - 1)

    async def reject(self, delivery: QueueDelivery, *, error_type: str, retryable: bool) -> None:
        next_attempt = delivery.attempt + 1
        target = self.retry_stream if retryable and next_attempt <= self.max_attempts else self.dlq_stream
        payload: Dict[str, str] = {
            "task_id": delivery.task_id,
            "attempt": str(next_attempt),
            "error_type": error_type[:120],
            "schema_version": "1",
        }
        await self._client.xadd(target, payload)
        if target == self.retry_stream:
            await self._client.xadd(self.stream, {"task_id": delivery.task_id, "attempt": str(next_attempt), "schema_version": "1"})
            self._last_depth += 1
        await self.ack(delivery)

    def qsize(self) -> int:
        return self._last_depth


def build_task_queue(*, redis_url: Optional[str], max_size: int) -> TaskQueue:
    if redis_url:
        return RedisStreamsTaskQueue(redis_url, max_size=max_size)
    return InMemoryTaskQueue(max_size=max_size)
