import asyncio

from src.api.task_queue import InMemoryTaskQueue, RedisStreamsTaskQueue


class FakeRedis:
    def __init__(self):
        self.streams = {}
        self.groups = set()
        self.acked = []
        self.deleted = []
        self.read_response = []
        self.claim_response = ["0-0", [], []]
        self.closed = False
        self.sequence = 100

    async def xgroup_create(self, stream, group, id="0", mkstream=False):
        self.groups.add((stream, group))
        self.streams.setdefault(stream, [])

    async def xlen(self, stream):
        return len(self.streams.get(stream, []))

    async def xadd(self, stream, fields):
        self.sequence += 1
        message_id = f"{self.sequence}-0"
        self.streams.setdefault(stream, []).append((message_id, dict(fields)))
        return message_id

    async def xautoclaim(self, *args, **kwargs):
        response = self.claim_response
        self.claim_response = ["0-0", [], []]
        return response

    async def xreadgroup(self, *args, **kwargs):
        return self.read_response

    async def xack(self, stream, group, message_id):
        self.acked.append((stream, group, message_id))

    async def xdel(self, stream, message_id):
        self.deleted.append((stream, message_id))
        self.streams[stream] = [item for item in self.streams.get(stream, []) if item[0] != message_id]

    async def aclose(self):
        self.closed = True


def test_in_memory_queue_capacity_and_ack():
    async def scenario():
        queue = InMemoryTaskQueue(max_size=1)
        await queue.start()
        assert await queue.enqueue("task-1") is True
        assert await queue.enqueue("task-2") is False
        delivery = await queue.reserve("worker-1")
        assert delivery.task_id == "task-1"
        await queue.ack(delivery)
        assert queue.qsize() == 0

    asyncio.run(scenario())


def test_redis_queue_creates_group_enqueues_and_acks():
    async def scenario():
        client = FakeRedis()
        queue = RedisStreamsTaskQueue("redis://test", client=client, max_size=2)
        await queue.start()
        assert ("recruit:tasks", "recruit-workers") in client.groups
        assert await queue.enqueue("task-1") is True
        message_id, fields = client.streams["recruit:tasks"][0]
        client.read_response = [["recruit:tasks", [(message_id, fields)]]]
        delivery = await queue.reserve("worker-1")
        assert delivery.task_id == "task-1"
        await queue.ack(delivery)
        assert client.acked == [("recruit:tasks", "recruit-workers", message_id)]
        assert client.deleted == [("recruit:tasks", message_id)]

    asyncio.run(scenario())


def test_redis_queue_reclaims_stale_pending_message_before_new_work():
    async def scenario():
        client = FakeRedis()
        client.claim_response = ["0-0", [("9-0", {"task_id": "stale", "attempt": "2"})], []]
        queue = RedisStreamsTaskQueue("redis://test", client=client)
        await queue.start()
        delivery = await queue.reserve("worker-recovery")
        assert (delivery.message_id, delivery.task_id, delivery.attempt) == ("9-0", "stale", 2)

    asyncio.run(scenario())


def test_redis_queue_retries_then_routes_to_dlq():
    async def scenario():
        client = FakeRedis()
        queue = RedisStreamsTaskQueue("redis://test", client=client, max_attempts=2)
        await queue.start()
        await queue.reject(
            type("Delivery", (), {"message_id": "1-0", "task_id": "task-1", "attempt": 1})(),
            error_type="WorkerLost",
            retryable=True,
        )
        assert client.streams["recruit:tasks:retry"][0][1]["attempt"] == "2"
        assert client.streams["recruit:tasks"][0][1]["attempt"] == "2"
        await queue.reject(
            type("Delivery", (), {"message_id": "2-0", "task_id": "task-1", "attempt": 2})(),
            error_type="WorkerLost",
            retryable=True,
        )
        assert client.streams["recruit:tasks:dlq"][0][1]["attempt"] == "3"

    asyncio.run(scenario())
