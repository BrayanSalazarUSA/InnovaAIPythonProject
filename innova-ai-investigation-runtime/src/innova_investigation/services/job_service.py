from __future__ import annotations

import re
from typing import Any

from fastapi import HTTPException

from .. import config as runtime_config
from ..core.job_store import (
    JOBS,
    JOBS_LOCK,
    now_iso,
    persist_job_state,
    restore_job_from_directory,
)


def get_or_restore_job(job_id: str):
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", str(job_id or "")):
        return None
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if job is not None:
        return job
    # Defensa adicional al hook de startup: permite recuperar un job puntual si
    # el directorio aparecio despues (por ejemplo, un volumen montado tarde).
    return restore_job_from_directory(runtime_config.OUTPUT_DIR / "api_jobs" / job_id)


def get_job_payload(job_id: str) -> dict[str, Any]:
    job = get_or_restore_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    # Person Tracking es un caso compuesto por varios jobs/camaras. El estado
    # persistido de un job puede quedar viejo despues de confirmar una camara
    # posterior, asi que se refresca desde case.json antes de contestar.
    try:
        from .person_tracking_service import refresh_person_tracking_case_payload

        refresh_person_tracking_case_payload(job_id, persist=True)
    except Exception:
        pass
    with JOBS_LOCK:
        return job.to_payload()


def request_job_cancellation(job_id: str) -> dict[str, Any]:
    job = get_or_restore_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    with JOBS_LOCK:
        if job.status != "running":
            return {"ok": True, "jobId": job_id, "status": job.status}
        job.cancel_requested = True
        job.stage = "cancelling"
        job.detail = "Cancellation requested. Stopping after the current microclip finishes..."
        job.updated_at = now_iso()
        persist_job_state(job)
        return {"ok": True, "jobId": job_id, "status": "cancelling"}
