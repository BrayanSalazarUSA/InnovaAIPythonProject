from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from ..core.job_store import now_iso


router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health")
def health() -> dict[str, Any]:
    return {"ok": True, "service": "investigation-mvp", "time": now_iso()}
