from __future__ import annotations

from typing import Any

from fastapi import APIRouter

from ..schemas.requests import BridgeNvrRequest, BridgeSnapshotRequest
from ..services.bridge_service import discover_cameras, fetch_snapshot


router = APIRouter(prefix="/api/bridge", tags=["bridge"])


@router.post("/discover-cameras")
def bridge_discover_cameras(payload: BridgeNvrRequest) -> dict[str, Any]:
    return discover_cameras(payload)


@router.post("/fetch-snapshot")
def bridge_fetch_snapshot(payload: BridgeSnapshotRequest) -> dict[str, Any]:
    return fetch_snapshot(payload)

