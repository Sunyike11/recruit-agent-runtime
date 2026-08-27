import hmac
from typing import Optional

from fastapi import APIRouter, Header, HTTPException, Request


router = APIRouter(prefix="/internal/worker", include_in_schema=False)


@router.post("/tasks/{task_id}/execute")
async def execute_task(
    task_id: str,
    request: Request,
    x_worker_token: Optional[str] = Header(default=None, alias="X-Worker-Token"),
    x_worker_id: Optional[str] = Header(default="go-dispatcher", alias="X-Worker-ID"),
):
    expected = str(getattr(request.app.state, "worker_token", "") or "")
    supplied = str(x_worker_token or "")
    if not expected:
        raise HTTPException(status_code=503, detail="External worker execution is disabled")
    if not supplied or not hmac.compare_digest(supplied, expected):
        raise HTTPException(status_code=401, detail="Invalid worker token")
    record, executed = await request.app.state.task_manager.execute_external(task_id, str(x_worker_id or "go-dispatcher"))
    return {
        "task_id": record.task_id,
        "status": record.status,
        "executed": executed,
        "disposition": "executed" if executed else "duplicate_or_terminal",
        "summary_only": True,
    }
