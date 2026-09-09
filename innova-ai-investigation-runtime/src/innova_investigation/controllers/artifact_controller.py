from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import FileResponse

from ..services.artifact_delivery_service import serve_job_artifact


router = APIRouter(prefix="/api/investigation/artifacts", tags=["investigation-artifacts"])


@router.get("/{job_id}/{artifact_path:path}")
def get_artifact(job_id: str, artifact_path: str) -> FileResponse:
    return serve_job_artifact(job_id, artifact_path)
