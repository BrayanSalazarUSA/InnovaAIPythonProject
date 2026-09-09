from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from ..services.job_service import get_job_payload, request_job_cancellation


router = APIRouter(prefix="/api/investigation/jobs", tags=["investigation-jobs"])


@router.get("/{job_id}")
def get_job(job_id: str) -> dict[str, Any]:
    return get_job_payload(job_id)


@router.post("/{job_id}/cancel")
def cancel_job(job_id: str) -> dict[str, Any]:
    return request_job_cancellation(job_id)
