from __future__ import annotations

from typing import Any

from fastapi import HTTPException

from ..core.job_store import JOBS, JOBS_LOCK, now_iso, persist_job_state


def get_job_payload(job_id: str) -> dict[str, Any]:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        return job.to_payload()


def request_job_cancellation(job_id: str) -> dict[str, Any]:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        if job.status != "running":
            return {"ok": True, "jobId": job_id, "status": job.status}
        job.cancel_requested = True
        job.stage = "cancelling"
        job.detail = "Cancellation requested. Stopping after the current microclip finishes..."
        job.updated_at = now_iso()
        persist_job_state(job)
        return {"ok": True, "jobId": job_id, "status": "cancelling"}
