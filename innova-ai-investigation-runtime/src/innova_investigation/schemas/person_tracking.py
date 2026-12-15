"""DTOs del modo Person Tracking."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class PersonTrackingParams(BaseModel):
    """Parametros ya resueltos de un barrido de persona en una camara.

    El controller construye esto a partir del formulario multipart; el service
    no sabe nada de FastAPI.
    """

    model_config = ConfigDict(extra="ignore")

    vendor: str
    host: str
    sdk_port: int
    http_port: int = 0
    nvr_id: str = ""
    nvr_name: str = ""
    username: str = ""
    password: str = ""
    camera_id: str = ""
    camera_name: str = ""
    logical_channel: int

    start_dt: Any
    end_dt: Any
    # Vacío = rango continuo normal. En un reintento contiene exactamente los
    # bloques que fallaron o quedaron pendientes durante un reinicio.
    retry_windows: list[dict[str, Any]] = Field(default_factory=list)

    # Ventana de descarga por bloque. El mismo patron que usa
    # roi-interaction-search: pedirle al NVR horas de golpe falla o tarda
    # muchisimo, y ademas impide mostrar resultados parciales.
    chunk_minutes: float = 12.0

    coarse_step_seconds: float = 2.0
    refine_step_seconds: float = 0.4
    match_threshold: float = 0.55
    gate_distance: float = 34.0

    max_segments: int = 24
    evidence_clip_seconds: float = 6.0
    keep_chunk_clips: bool = False

    case_name: str = "person-tracking"
    property_id: str = ""
    property_name: str = ""


class PersonTrackingSegment(BaseModel):
    """Un tramo en el que el sistema cree haber visto al sujeto."""

    model_config = ConfigDict(extra="allow")

    segmentId: str
    cameraId: str = ""
    cameraName: str = ""
    logicalChannel: int = 0
    score: float
    rawScore: float = 0.0
    gateDistance: float = 0.0
    startDt: str
    endDt: str
    durationSeconds: float = 0.0
    hitCount: int = 0
    isMatch: bool = False
    chunkIndex: int = 0
    cropUrl: str = ""
    frameUrl: str = ""
    clipUrl: str = ""
    bbox: list[int] = Field(default_factory=list)


class ConfirmSegmentRequest(BaseModel):
    """El investigador marca un candidato como el sujeto, o lo descarta."""

    model_config = ConfigDict(extra="ignore")

    segmentId: str
    decision: str = "match"  # "match" | "reject"


class NextCameraRequest(BaseModel):
    """Continuar el rastreo en otra camara, elegida por el investigador.

    No hay grafo de camaras ni inferencia de topologia: el investigador sabe que
    el pasillo sigue al chute, y lo elige. El sistema solo propone la ventana de
    tiempo a partir del ultimo avistamiento confirmado.
    """

    model_config = ConfigDict(extra="ignore")

    cameraId: str = ""
    cameraName: str = ""
    logicalChannel: int

    # Datos del NVR de la camara destino: puede estar en otro NVR que el origen.
    nvrId: str = ""
    nvrName: str = ""
    vendor: str = ""
    host: str = ""
    httpPort: int = 0
    sdkPort: int = 0
    username: str = ""
    password: str | None = None
    propertyId: str = ""
    propertyName: str = ""

    # "after" = a donde fue | "before" = de donde venia | "around" = ambos lados
    direction: str = "after"
    windowMinutes: float = 10.0
    # Margen adicional al otro lado del avistamiento. Compensa el desfase
    # entre relojes de NVR/camaras y el tiempo real de transito entre vistas.
    handoffBufferMinutes: float = 4.0

    # Si vienen, mandan sobre la ventana propuesta.
    startDt: str = ""
    endDt: str = ""

    chunkMinutes: float = 12.0
    coarseStepSeconds: float = 2.0
    refineStepSeconds: float = 0.4
    maxSegments: int = 24
