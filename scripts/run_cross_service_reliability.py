import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
import uuid


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run PostgreSQL + Redis + Go cross-service smoke tests.")
    parser.add_argument("--api-port", type=int, default=18765)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=30.0)
    return parser.parse_args(argv)


def _request(method, url, *, headers=None, payload=None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    request = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    if data is not None:
        request.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(request, timeout=5) as response:
        return response.status, json.loads(response.read().decode("utf-8"))


def _wait_ready(base_url, timeout):
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            status, payload = _request("GET", f"{base_url}/readyz")
            if status == 200 and payload.get("external_worker_enabled"):
                return
        except (OSError, urllib.error.URLError):
            pass
        time.sleep(0.2)
    raise RuntimeError("smoke API did not become ready")


def _submit(base_url, tenant, key):
    _, payload = _request(
        "POST",
        f"{base_url}/matching/tasks",
        headers={"X-Tenant-ID": tenant, "Idempotency-Key": key},
        payload={"jd_text": "deterministic cross-service reliability smoke"},
    )
    return payload["task_id"]


def _wait_status(base_url, tenant, task_ids, expected, timeout):
    remaining = set(task_ids)
    deadline = time.time() + timeout
    while remaining and time.time() < deadline:
        for task_id in list(remaining):
            _, payload = _request("GET", f"{base_url}/tasks/{task_id}", headers={"X-Tenant-ID": tenant})
            if payload["status"] == expected:
                remaining.remove(task_id)
            elif payload["status"] in {"failed", "cancelled"}:
                raise RuntimeError(f"task {task_id} ended as {payload['status']}")
        if remaining:
            time.sleep(0.2)
    if remaining:
        raise RuntimeError(f"tasks did not reach {expected}: {sorted(remaining)}")


def _wait_pending_zero(redis_url, stream, group, timeout):
    from redis import Redis

    client = Redis.from_url(redis_url, decode_responses=True)
    deadline = time.time() + timeout
    while time.time() < deadline:
        if int(client.xpending(stream, group).get("pending", 0)) == 0:
            client.close()
            return
        time.sleep(0.2)
    client.close()
    raise RuntimeError("Redis pending entries were not reclaimed")


def _start(command, env):
    return subprocess.Popen(command, cwd=PROJECT_ROOT, env=env, start_new_session=True)


def _stop(process):
    if process is None or process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=5)


def _kill(process):
    if process is None or process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGKILL)
    process.wait(timeout=5)


def main(argv=None):
    args = parse_args(argv)
    env = os.environ.copy()
    required = ["RECRUIT_RUNTIME_DATABASE_URL", "RECRUIT_REDIS_URL", "RECRUIT_WORKER_TOKEN"]
    missing = [key for key in required if not env.get(key)]
    if missing:
        raise SystemExit("missing environment variables: " + ", ".join(missing))
    base_url = f"http://127.0.0.1:{args.api_port}"
    env.update({
        "RECRUIT_API_BASE_URL": base_url,
        "RECRUIT_EXTERNAL_WORKER": "true",
        "RECRUIT_RECLAIM_IDLE_SECONDS": "2",
        "RECRUIT_WORKER_CONCURRENCY": "4",
        "RECRUIT_SMOKE_DELAY_MS": "1200",
        "PYTHONPATH": str(PROJECT_ROOT),
    })
    go_binary = PROJECT_ROOT / "go-worker" / "recruit-go-worker"
    subprocess.run(["go", "build", "-o", str(go_binary), "."], cwd=PROJECT_ROOT / "go-worker", check=True, env=env)
    api = worker = None
    tenant = "smoke_" + uuid.uuid4().hex[:12]
    try:
        api = _start([sys.executable, "-m", "uvicorn", "scripts.cross_service_smoke_app:app", "--host", "127.0.0.1", "--port", str(args.api_port)], env)
        _wait_ready(base_url, args.timeout)
        worker = _start([str(go_binary)], env)
        first = _submit(base_url, tenant, "initial")
        _wait_status(base_url, tenant, [first], "completed", args.timeout)

        interrupted = _submit(base_url, tenant, "worker-crash")
        _wait_status(base_url, tenant, [interrupted], "running", args.timeout)
        _kill(worker)
        worker = None
        _wait_status(base_url, tenant, [interrupted], "completed", args.timeout)
        worker = _start([str(go_binary)], env)
        _wait_pending_zero(env["RECRUIT_REDIS_URL"], "recruit:tasks", "recruit-workers", args.timeout)

        _stop(worker)
        worker = None
        backlog = [_submit(base_url, tenant, f"backlog-{index}") for index in range(args.concurrency)]
        _wait_status(base_url, tenant, backlog, "queued", 3)
        worker = _start([str(go_binary)], env)
        _wait_status(base_url, tenant, backlog, "completed", args.timeout)
        print(json.dumps({"status": "passed", "tenant": tenant, "completed_tasks": len(backlog) + 2, "backlog_recovered": len(backlog), "worker_crash_recovered": True, "summary_only": True}))
        return 0
    finally:
        _stop(worker)
        _stop(api)
        if go_binary.exists():
            go_binary.unlink()


if __name__ == "__main__":
    raise SystemExit(main())
