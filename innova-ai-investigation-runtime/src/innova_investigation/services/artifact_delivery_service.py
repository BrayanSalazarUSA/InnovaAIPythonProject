from __future__ import annotations

from pathlib import Path

from fastapi import HTTPException
from fastapi.responses import FileResponse

from .. import config as runtime_config
from ..core.job_store import JOBS, JOBS_LOCK


OUTPUT_ROOT = runtime_config.OUTPUT_DIR / "api_jobs"


def serve_job_artifact(job_id: str, artifact_path: str) -> FileResponse:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        job_dir = job.job_dir if job else OUTPUT_ROOT / job_id

    if not job_dir.exists():
        raise HTTPException(status_code=404, detail="Job not found")

    candidate = (job_dir / artifact_path).resolve()
    if job_dir not in candidate.parents and candidate != job_dir:
        raise HTTPException(status_code=400, detail="Invalid artifact path")
    if not candidate.exists():
        raise HTTPException(status_code=404, detail="Artifact not found")
    media_type = "video/mp4" if candidate.suffix.lower() == ".mp4" else None
    return FileResponse(str(candidate), media_type=media_type)
