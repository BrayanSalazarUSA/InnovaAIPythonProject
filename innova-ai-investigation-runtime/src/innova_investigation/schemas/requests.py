from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict


class DeepSearchRequest(BaseModel):
    selectedHitIndex: int | None = None
    selectedCheckIndex: int | None = None
    selectedAbsoluteSeconds: float | None = None
    investigationRadius: float = 25.0
    similarityThreshold: float = 0.58
    preferWindow: bool = False


class TrackPersonRequest(BaseModel):
    vendor: str
    host: str
    httpPort: int = 0
    sdkPort: int
    nvrName: str = ""
    nvrId: str = ""
    username: str = ""
    password: str | None = None
    logicalChannel: int
    cameraId: str = ""
    cameraName: str = ""
    startDt: str
    endDt: str
    similarityThreshold: float = 0.45
    coarseStepSeconds: float = 2.0
    refineStepSeconds: float = 1.0
    investigationRadius: float = 20.0
    selectedPersonIndex: int | None = None
    referenceUrls: list[str] | None = None
    discoveryOnly: bool = False


class BridgeNvrRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    vendor: str = ""
    host: str = ""
    httpPort: int | None = 80
    sdkPort: int | None = 8000
    rtspPort: int | None = 554
    nvrName: str = ""
    nvrId: str = ""
    username: str = ""
    password: str | None = None
    bridgeHost: str = ""
    bridgeUser: str = ""
    bridgeSdkPath: str = ""


class BridgeSnapshotRequest(BridgeNvrRequest):
    logicalChannel: int | None = None
    streamVariant: str = "sub"
    timeoutSeconds: int | None = 12
    deep: bool = False


JsonDict = dict[str, Any]

