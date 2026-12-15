"""Rutas del modo Person Tracking.

Controller delgado, como pide ARCHITECTURE.md: valida, resuelve credenciales y
delega en ``services/person_tracking_service.py``.

El polling y la cancelacion NO se duplican aqui: ya los sirve
``controllers/job_controller.py`` en ``/api/investigation/jobs/{job_id}``.
"""

from __future__ import annotations

import json
import shutil
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, Request, UploadFile

from .. import config as runtime_config
from ..core.job_store import JOBS, JOBS_LOCK, JobState, now_iso, persist_job_state
from ..core.vendor import normalize_vendor
from ..integrations.nvr_profiles import (
    load_backend_nvr_profile,
    load_backend_nvr_profile_by_hint,
)
from ..person_tracking.case_store import load_case
from ..schemas.person_tracking import (
    ConfirmSegmentRequest,
    NextCameraRequest,
    PersonTrackingParams,
)
from ..services.artifact_service import resolve_public_api_base
from ..services.job_service import get_or_restore_job
from ..services.person_tracking_service import (
    confirm_segment,
    get_case_timeline,
    persist_person_tracking_retry_context,
    resolve_nvr_credentials,
    run_person_tracking_job,
    suggest_next_window,
)


router = APIRouter(prefix="/api/investigation/person-tracking", tags=["person-tracking"])

OUTPUT_ROOT = runtime_config.OUTPUT_DIR / "api_jobs"

# La ROI del operador tiene que cubrir algo de persona, pero no medio frame.
# Tope de fotos de referencia extra. Tres angulos ya aportan; mas alla el
# rendimiento no compensa y el operador rara vez tiene mas.
MAX_EXTRA_REFERENCE_IMAGES = 3

MIN_ROI_AREA = 0.0008
MAX_ROI_AREA = 0.90


def _clamp(value: Any, *, default: float, minimum: float, maximum: float) -> float:
    try:
        number = float(value)
    except Exception:
        return default
    if number != number:  # NaN
        return default
    return max(minimum, min(maximum, number))


def _parse_iso_dt(value: str) -> datetime:
    raw = str(value or "").strip().replace("Z", "")
    return datetime.fromisoformat(raw)


def _parse_roi(raw_roi: str | None) -> dict[str, float] | None:
    """Acepta el mismo formato que ya manda el frontend para el modo objeto."""
    raw = str(raw_roi or "").strip()
    if not raw:
        return None
    try:
        if raw.startswith("{") or raw.startswith("["):
            parsed = json.loads(raw)
        else:
            parsed = [float(part) for part in raw.replace(";", ",").split(",") if part.strip()]

        if isinstance(parsed, list):
            if len(parsed) != 4:
                raise ValueError("La ROI debe traer 4 valores: x,y,width,height.")
            x, y, width, height = [float(v) for v in parsed]
        elif isinstance(parsed, dict):
            if isinstance(parsed.get("roi"), dict):
                parsed = parsed["roi"]
            x = float(parsed.get("x", parsed.get("left", 0.0)))
            y = float(parsed.get("y", parsed.get("top", 0.0)))
            width = float(parsed.get("width", parsed.get("w", 0.0)))
            height = float(parsed.get("height", parsed.get("h", 0.0)))
        else:
            raise ValueError("Formato de ROI no soportado.")
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"ROI invalida: {exc}") from exc

    if width <= 0 or height <= 0 or x < 0 or y < 0:
        raise ValueError("La ROI debe usar coordenadas normalizadas positivas.")
    if x + width > 1.0001 or y + height > 1.0001:
        raise ValueError("La ROI debe quedar dentro del frame normalizado [0,1].")

    area = width * height
    if area < MIN_ROI_AREA:
        raise ValueError(f"La ROI es demasiado pequena ({area:.5f}). Marca mejor a la persona.")
    if area > MAX_ROI_AREA:
        raise ValueError(f"La ROI es demasiado grande ({area:.3f}). Marca solo a la persona.")

    return {
        "x": round(x, 6),
        "y": round(y, 6),
        "width": round(width, 6),
        "height": round(height, 6),
        "area": round(area, 6),
        "coordinateSpace": "normalized",
    }


@router.post("/search")
async def start_person_tracking_search(
    request: Request,
    background: BackgroundTasks,
    queryImage: UploadFile = File(...),
    # Fotos adicionales de la MISMA persona. El motor ya sabe trabajar con varias
    # (ReferenceGallery.add_positive_crop), solo faltaba que el endpoint las
    # dejara entrar: mas angulos y mas poses mejoran el match. Opcional, asi que
    # quien mande una sola imagen sigue funcionando igual que antes.
    extraQueryImages: list[UploadFile] = File(default=[]),
    vendor: str = Form(""),
    host: str = Form(""),
    httpPort: int = Form(0),
    sdkPort: int = Form(0),
    nvrId: str = Form(""),
    nvrName: str = Form(""),
    username: str = Form(""),
    password: str | None = Form(None),
    cameraId: str = Form(""),
    cameraName: str = Form(""),
    logicalChannel: int = Form(...),
    startDt: str = Form(...),
    endDt: str = Form(...),
    propertyId: str = Form(""),
    propertyName: str = Form(""),
    caseName: str = Form("person-tracking"),
    personRoi: str = Form(""),
    chunkMinutes: float = Form(12.0),
    coarseStepSeconds: float = Form(2.0),
    refineStepSeconds: float = Form(0.4),
    matchThreshold: float = Form(0.55),
    gateDistance: float = Form(34.0),
    maxSegments: int = Form(24),
    evidenceClipSeconds: float = Form(6.0),
    keepChunkClips: bool = Form(False),
) -> dict[str, Any]:
    """Arranca un barrido de la persona de referencia en UNA camara.

    A diferencia de ``/first-appearance``, aqui no hay tope de rango: el barrido
    va por bloques, asi que se puede pedir un dia entero. Lo que crece es el
    tiempo, no el riesgo de que falle la descarga.
    """
    # -- perfil del NVR ---------------------------------------------------
    resolved_vendor = str(vendor or "").strip()
    resolved_host = str(host or "").strip()
    resolved_http_port = int(httpPort or 0)
    resolved_sdk_port = int(sdkPort or 0)
    resolved_nvr_name = str(nvrName or "").strip()

    backend_profile = load_backend_nvr_profile(nvrId) or load_backend_nvr_profile_by_hint(
        nvr_name=nvrName, property_id=propertyId, property_name=propertyName, host=host
    )
    if backend_profile:
        resolved_vendor = str(backend_profile.get("brand") or backend_profile.get("vendor") or resolved_vendor or "").strip()
        resolved_host = str(backend_profile.get("host") or resolved_host or "").strip()
        resolved_http_port = int(backend_profile.get("httpPort") or resolved_http_port or 0)
        resolved_sdk_port = int(backend_profile.get("sdkPort") or resolved_sdk_port or 0)
        resolved_nvr_name = str(backend_profile.get("name") or resolved_nvr_name or "").strip()

    normalized_vendor = normalize_vendor(resolved_vendor)
    if normalized_vendor not in ("hikvision", "dahua"):
        raise HTTPException(status_code=400, detail=f"Vendor no soportado para person tracking: {resolved_vendor or vendor}")
    if not resolved_host or not resolved_sdk_port:
        raise HTTPException(
            status_code=400,
            detail=(
                "Falta host o sdkPort del NVR. "
                f"nvrId={nvrId or '-'}, nvrName={resolved_nvr_name or '-'}, "
                f"host={resolved_host or '-'}, sdkPort={resolved_sdk_port or 0}, "
                f"backendProfile={'si' if backend_profile else 'no'}."
            ),
        )

    resolved_user, resolved_pass = resolve_nvr_credentials(
        nvr_id=nvrId,
        nvr_name=resolved_nvr_name,
        vendor=normalized_vendor,
        host=resolved_host,
        http_port=resolved_http_port,
        sdk_port=resolved_sdk_port,
        username=username,
        password=password,
    )
    if not resolved_user or not resolved_pass:
        raise HTTPException(
            status_code=400,
            detail="No encontre credenciales validas del NVR para rastrear a la persona.",
        )

    # -- rango ------------------------------------------------------------
    try:
        start_dt = _parse_iso_dt(startDt)
        end_dt = _parse_iso_dt(endDt)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Fechas invalidas: {exc}") from exc
    if end_dt <= start_dt:
        raise HTTPException(status_code=400, detail="endDt debe ser mayor que startDt.")
    # El operador escribe la hora del NVR (Florida), no la suya (Bogota). Damos
    # margen para cualquier zona horaria. Ver config.FUTURE_RANGE_TOLERANCE_HOURS.
    latest_searchable = datetime.now() + timedelta(
        hours=runtime_config.FUTURE_RANGE_TOLERANCE_HOURS
    )
    if start_dt > latest_searchable or end_dt > latest_searchable:
        raise HTTPException(
            status_code=400,
            detail="Pick a date and time in the past. We cannot search future recordings.",
        )

    try:
        roi = _parse_roi(personRoi)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    # -- job --------------------------------------------------------------
    job_id = uuid.uuid4().hex
    job_dir = OUTPUT_ROOT / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    reference_path = job_dir / f"query_{Path(queryImage.filename or 'reference.jpg').name}"
    with reference_path.open("wb") as handle:
        shutil.copyfileobj(queryImage.file, handle)

    extra_reference_paths: list[str] = []
    for index, extra in enumerate(extraQueryImages or [], start=1):
        if extra is None or not getattr(extra, "filename", ""):
            continue
        if len(extra_reference_paths) >= MAX_EXTRA_REFERENCE_IMAGES:
            break
        safe_name = Path(extra.filename or f"extra_{index}.jpg").name
        extra_path = job_dir / f"query_extra_{index:02d}_{safe_name}"
        try:
            with extra_path.open("wb") as handle:
                shutil.copyfileobj(extra.file, handle)
            extra_reference_paths.append(str(extra_path))
        except Exception:
            # Una foto extra que no se pudo guardar no vale tumbar el caso: la
            # referencia principal alcanza para trabajar.
            continue

    params = PersonTrackingParams(
        vendor=normalized_vendor,
        host=resolved_host,
        sdk_port=resolved_sdk_port,
        http_port=resolved_http_port,
        nvr_id=nvrId,
        nvr_name=resolved_nvr_name,
        username=resolved_user,
        password=resolved_pass,
        camera_id=str(cameraId or "").strip(),
        camera_name=str(cameraName or "").strip(),
        logical_channel=int(logicalChannel),
        start_dt=start_dt,
        end_dt=end_dt,
        chunk_minutes=_clamp(chunkMinutes, default=12.0, minimum=2.0, maximum=30.0),
        coarse_step_seconds=_clamp(coarseStepSeconds, default=2.0, minimum=0.5, maximum=8.0),
        # Por debajo de ~0.5s es donde ByteTrack asocia bien; por eso el
        # refinamiento no se deja subir mas alla de 1s.
        refine_step_seconds=_clamp(refineStepSeconds, default=0.4, minimum=0.15, maximum=1.0),
        match_threshold=_clamp(matchThreshold, default=0.55, minimum=0.2, maximum=0.95),
        gate_distance=_clamp(gateDistance, default=34.0, minimum=10.0, maximum=120.0),
        max_segments=int(_clamp(maxSegments, default=24, minimum=4, maximum=100)),
        evidence_clip_seconds=_clamp(evidenceClipSeconds, default=6.0, minimum=2.0, maximum=30.0),
        keep_chunk_clips=bool(keepChunkClips),
        case_name=str(caseName or "person-tracking").strip(),
        property_id=str(propertyId or "").strip(),
        property_name=str(propertyName or "").strip(),
    )

    job = JobState(
        job_id=job_id,
        created_at=now_iso(),
        updated_at=now_iso(),
        status="running",
        stage="prepare",
        detail="Job creado. Preparando rastreo de persona...",
        progress=0.02,
        base_url=resolve_public_api_base(request),
        job_dir=job_dir,
    )
    with JOBS_LOCK:
        JOBS[job_id] = job
        persist_job_state(job)

    persist_person_tracking_retry_context(
        job_dir,
        params,
        reference_image_path=reference_path,
        roi=roi,
        inherited_positives=extra_reference_paths or None,
    )

    background.add_task(
        run_person_tracking_job,
        job_id=job_id,
        params=params,
        reference_image_path=reference_path,
        roi=roi,
        inherited_positives=extra_reference_paths or None,
    )

    return {
        "jobId": job_id,
        "mode": "person_tracking",
        "cameraId": params.camera_id,
        "cameraName": params.camera_name,
        "startDt": start_dt.isoformat(timespec="seconds"),
        "endDt": end_dt.isoformat(timespec="seconds"),
        "chunkMinutes": params.chunk_minutes,
    }


# --------------------------------------------------------------------------
# Flujo del caso: confirmar, siguiente camara, ruta
# --------------------------------------------------------------------------
#
# Estos tres endpoints son lo que reemplaza a "confirmar objeto -> deep search"
# del modo objeto. En el modo persona esos dos pasos no tienen sentido: alli se
# encuentra una cosa y DESPUES se busca quien la manipulo; aqui la persona es el
# objetivo desde el primer frame.


def _retry_windows_from_state(
    context: dict[str, Any],
    summary: dict[str, Any],
    *,
    interrupted: bool,
) -> list[dict[str, str]]:
    """Devuelve solo huecos; nunca repite bloques ya confirmados como procesados."""
    failed = summary.get("failedBlocks") if isinstance(summary.get("failedBlocks"), list) else []
    windows: list[dict[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for item in failed:
        if not isinstance(item, dict):
            continue
        start = str(item.get("startDt") or "")
        end = str(item.get("endDt") or "")
        if start and end and (start, end) not in seen:
            seen.add((start, end))
            windows.append({"startDt": start, "endDt": end})
    if not interrupted:
        return windows

    try:
        cursor = _parse_iso_dt(str(context.get("startDt") or ""))
        end_dt = _parse_iso_dt(str(context.get("endDt") or ""))
        chunk_delta = timedelta(minutes=float(context.get("chunkMinutes") or 12.0))
    except Exception:
        return windows

    processed = {
        (str(item.get("startDt") or ""), str(item.get("endDt") or ""))
        for item in (summary.get("processedBlocks") or [])
        if isinstance(item, dict)
    }
    while cursor < end_dt:
        block_end = min(end_dt, cursor + chunk_delta)
        start = cursor.isoformat(timespec="seconds")
        end = block_end.isoformat(timespec="seconds")
        if (start, end) not in processed and (start, end) not in seen:
            seen.add((start, end))
            windows.append({"startDt": start, "endDt": end})
        cursor = block_end
    return windows


@router.post("/{job_id}/retry-failed")
def retry_failed_person_tracking_blocks(
    job_id: str,
    request: Request,
    background: BackgroundTasks,
) -> dict[str, Any]:
    """Reanuda el mismo job y procesa exclusivamente sus huecos temporales."""
    job = get_or_restore_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    with JOBS_LOCK:
        if job.status in {"running", "cancelling"}:
            raise HTTPException(status_code=409, detail="The job is already running.")
        previous = dict(job.result or job.partial_result or {})
        interrupted = bool(job.failure and job.failure.get("kind") == "runtime_restart")
        job_dir = job.job_dir

    context_path = job_dir / "person_tracking" / "retry_context.json"
    try:
        context = json.loads(context_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise HTTPException(
            status_code=409,
            detail="This job predates retry checkpoints and cannot be resumed safely.",
        ) from exc
    if not isinstance(context, dict):
        raise HTTPException(status_code=409, detail="The retry checkpoint is invalid.")

    summary = previous.get("summary") if isinstance(previous.get("summary"), dict) else {}
    retry_windows = _retry_windows_from_state(context, summary, interrupted=interrupted)
    if not retry_windows:
        raise HTTPException(status_code=409, detail="There are no failed or interrupted blocks to retry.")

    resolved_user, resolved_pass = resolve_nvr_credentials(
        nvr_id=str(context.get("nvrId") or ""),
        nvr_name=str(context.get("nvrName") or ""),
        vendor=str(context.get("vendor") or ""),
        host=str(context.get("host") or ""),
        http_port=int(context.get("httpPort") or 0),
        sdk_port=int(context.get("sdkPort") or 0),
        username=str(context.get("username") or ""),
        password=None,
    )
    if not resolved_user or not resolved_pass:
        raise HTTPException(
            status_code=409,
            detail="The NVR credentials could not be refreshed for this retry.",
        )

    try:
        params = PersonTrackingParams(
            vendor=str(context.get("vendor") or ""),
            host=str(context.get("host") or ""),
            sdk_port=int(context.get("sdkPort") or 0),
            http_port=int(context.get("httpPort") or 0),
            nvr_id=str(context.get("nvrId") or ""),
            nvr_name=str(context.get("nvrName") or ""),
            username=resolved_user,
            password=resolved_pass,
            camera_id=str(context.get("cameraId") or ""),
            camera_name=str(context.get("cameraName") or ""),
            logical_channel=int(context.get("logicalChannel") or 0),
            start_dt=_parse_iso_dt(str(context.get("startDt") or "")),
            end_dt=_parse_iso_dt(str(context.get("endDt") or "")),
            retry_windows=retry_windows,
            chunk_minutes=float(context.get("chunkMinutes") or 12.0),
            coarse_step_seconds=float(context.get("coarseStepSeconds") or 2.0),
            refine_step_seconds=float(context.get("refineStepSeconds") or 0.4),
            match_threshold=float(context.get("matchThreshold") or 0.55),
            gate_distance=float(context.get("gateDistance") or 34.0),
            max_segments=int(context.get("maxSegments") or 24),
            evidence_clip_seconds=float(context.get("evidenceClipSeconds") or 6.0),
            keep_chunk_clips=bool(context.get("keepChunkClips", False)),
            case_name=str(context.get("caseName") or "person-tracking"),
            property_id=str(context.get("propertyId") or ""),
            property_name=str(context.get("propertyName") or ""),
        )
    except Exception as exc:
        raise HTTPException(status_code=409, detail=f"The retry checkpoint is incomplete: {exc}") from exc

    reference_path = Path(str(context.get("referenceImagePath") or ""))
    roi = context.get("roi") if isinstance(context.get("roi"), dict) else None
    if not reference_path.exists():
        reference_path = job_dir / "person_tracking" / "reference" / "reference_person.jpg"
        roi = None
    if not reference_path.exists():
        raise HTTPException(status_code=409, detail="The person reference image is no longer available.")

    inherited_positives = [
        str(path) for path in (context.get("inheritedPositives") or []) if Path(str(path)).exists()
    ]
    inherited_negatives = [
        str(path) for path in (context.get("inheritedNegatives") or []) if Path(str(path)).exists()
    ]
    case_root_job_id = str(context.get("caseRootJobId") or "")
    case_dir = job_dir if not case_root_job_id else job_dir.parent / case_root_job_id
    case_state = load_case(case_dir)
    if case_state is not None:
        inherited_positives = [path for path in case_state.positives if Path(path).exists()]
        inherited_negatives = [path for path in case_state.negatives if Path(path).exists()]

    with JOBS_LOCK:
        if job.status in {"running", "cancelling"}:
            raise HTTPException(status_code=409, detail="The job is already running.")
        job.status = "running"
        job.stage = "retry_prepare"
        job.detail = f"Retrying {len(retry_windows)} failed or interrupted block(s)..."
        job.progress = 0.02
        job.error = ""
        job.failure = None
        job.cancel_requested = False
        job.base_url = resolve_public_api_base(request)
        job.result = previous
        job.partial_result = previous
        job.updated_at = now_iso()
        persist_job_state(job)

    background.add_task(
        run_person_tracking_job,
        job_id=job_id,
        params=params,
        reference_image_path=reference_path,
        roi=roi,
        case_root_job_id=case_root_job_id,
        inherited_positives=inherited_positives or None,
        inherited_negatives=inherited_negatives or None,
        resume_existing=True,
    )
    return {
        "jobId": job_id,
        "status": "running",
        "retriedBlocks": len(retry_windows),
        "mode": "person_tracking",
    }


@router.post("/{job_id}/confirm")
def confirm_person_segment(job_id: str, payload: ConfirmSegmentRequest) -> dict[str, Any]:
    """El investigador marca un candidato: es el, o no es el.

    Es el paso que mas mueve la precision de todo el modo. Cada confirmacion
    agrega un recorte real de estas camaras a la galeria; cada rechazo agrega un
    negativo duro. Los candidatos restantes se re-scorean al instante, sin
    volver a descargar ni analizar nada.
    """
    try:
        return confirm_segment(
            job_id=job_id,
            segment_id=str(payload.segmentId or "").strip(),
            decision=str(payload.decision or "match"),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/{job_id}/next-camera/suggest")
def suggest_next_camera_window(
    job_id: str,
    direction: str = "after",
    windowMinutes: float = 10.0,
    handoffBufferMinutes: float = 4.0,
) -> dict[str, Any]:
    """Ventana de tiempo propuesta para la siguiente camara.

    Solo propone: el investigador la puede cambiar antes de lanzar.
    """
    try:
        window = suggest_next_window(
            job_id=job_id,
            direction=str(direction or "after"),
            window_minutes=_clamp(windowMinutes, default=10.0, minimum=1.0, maximum=180.0),
            handoff_buffer_minutes=_clamp(handoffBufferMinutes, default=4.0, minimum=0.0, maximum=30.0),
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    # Las rutas de disco no salen al navegador.
    return {
        key: value
        for key, value in window.items()
        if key not in ("positives", "negatives", "referencePath", "startDtObj", "endDtObj")
    }


@router.post("/{job_id}/next-camera")
async def start_next_camera(
    job_id: str,
    payload: NextCameraRequest,
    request: Request,
    background: BackgroundTasks,
) -> dict[str, Any]:
    """Continua el rastreo en la camara que eligio el investigador.

    Crea un job NUEVO ligado al mismo caso, en vez de mutar el job anterior: asi
    cada tramo conserva su propio progreso, su propia cancelacion y su propia
    evidencia, y la investigacion queda auditable camara por camara.

    El job nuevo arranca con la galeria enriquecida: la foto original mas todos
    los recortes que el investigador ya confirmo.
    """
    try:
        window = suggest_next_window(
            job_id=job_id,
            direction=str(payload.direction or "after"),
            window_minutes=_clamp(payload.windowMinutes, default=10.0, minimum=1.0, maximum=180.0),
            handoff_buffer_minutes=_clamp(payload.handoffBufferMinutes, default=4.0, minimum=0.0, maximum=30.0),
        )
    except LookupError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    reference_path = Path(str(window.get("referencePath") or ""))
    if not reference_path.exists():
        raise HTTPException(
            status_code=400,
            detail="No encontre la imagen de referencia del caso. Vuelve a lanzar la busqueda inicial.",
        )

    # La referencia principal ya se usa como imagen de entrada del job nuevo.
    # No debe entrar una segunda vez como positivo heredado: desperdicia una
    # vista de la galería y escondía las fotos iniciales extra en el contador.
    try:
        reference_key = reference_path.resolve()
    except OSError:
        reference_key = reference_path
    inherited_positives: list[str] = []
    for raw_path in window.get("positives") or []:
        candidate = Path(str(raw_path))
        try:
            candidate_key = candidate.resolve()
        except OSError:
            candidate_key = candidate
        if candidate_key == reference_key:
            continue
        normalized = str(candidate)
        if normalized and normalized not in inherited_positives:
            inherited_positives.append(normalized)

    # Ventana: la propuesta, salvo que el investigador la haya ajustado.
    start_dt = window["startDtObj"]
    end_dt = window["endDtObj"]
    if payload.startDt and payload.endDt:
        try:
            start_dt = _parse_iso_dt(payload.startDt)
            end_dt = _parse_iso_dt(payload.endDt)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Fechas invalidas: {exc}") from exc
    if end_dt <= start_dt:
        raise HTTPException(status_code=400, detail="endDt debe ser mayor que startDt.")

    # NVR de la camara destino: puede ser otro que el de la camara de origen.
    resolved_vendor = str(payload.vendor or "").strip()
    resolved_host = str(payload.host or "").strip()
    resolved_http_port = int(payload.httpPort or 0)
    resolved_sdk_port = int(payload.sdkPort or 0)
    resolved_nvr_name = str(payload.nvrName or "").strip()

    backend_profile = load_backend_nvr_profile(payload.nvrId) or load_backend_nvr_profile_by_hint(
        nvr_name=payload.nvrName,
        property_id=payload.propertyId,
        property_name=payload.propertyName,
        host=payload.host,
    )
    if backend_profile:
        resolved_vendor = str(backend_profile.get("brand") or backend_profile.get("vendor") or resolved_vendor or "").strip()
        resolved_host = str(backend_profile.get("host") or resolved_host or "").strip()
        resolved_http_port = int(backend_profile.get("httpPort") or resolved_http_port or 0)
        resolved_sdk_port = int(backend_profile.get("sdkPort") or resolved_sdk_port or 0)
        resolved_nvr_name = str(backend_profile.get("name") or resolved_nvr_name or "").strip()

    normalized_vendor = normalize_vendor(resolved_vendor)
    if normalized_vendor not in ("hikvision", "dahua"):
        raise HTTPException(status_code=400, detail=f"Vendor no soportado: {resolved_vendor or payload.vendor}")
    if not resolved_host or not resolved_sdk_port:
        raise HTTPException(status_code=400, detail="Falta host o sdkPort del NVR de la camara destino.")

    resolved_user, resolved_pass = resolve_nvr_credentials(
        nvr_id=payload.nvrId,
        nvr_name=resolved_nvr_name,
        vendor=normalized_vendor,
        host=resolved_host,
        http_port=resolved_http_port,
        sdk_port=resolved_sdk_port,
        username=payload.username,
        password=payload.password,
    )
    if not resolved_user or not resolved_pass:
        raise HTTPException(status_code=400, detail="No encontre credenciales validas para la camara destino.")

    new_job_id = uuid.uuid4().hex
    new_job_dir = OUTPUT_ROOT / new_job_id
    new_job_dir.mkdir(parents=True, exist_ok=True)

    params = PersonTrackingParams(
        vendor=normalized_vendor,
        host=resolved_host,
        sdk_port=resolved_sdk_port,
        http_port=resolved_http_port,
        nvr_id=payload.nvrId,
        nvr_name=resolved_nvr_name,
        username=resolved_user,
        password=resolved_pass,
        camera_id=str(payload.cameraId or "").strip(),
        camera_name=str(payload.cameraName or "").strip(),
        logical_channel=int(payload.logicalChannel),
        start_dt=start_dt,
        end_dt=end_dt,
        chunk_minutes=_clamp(payload.chunkMinutes, default=12.0, minimum=2.0, maximum=30.0),
        coarse_step_seconds=_clamp(payload.coarseStepSeconds, default=2.0, minimum=0.5, maximum=8.0),
        refine_step_seconds=_clamp(payload.refineStepSeconds, default=0.4, minimum=0.15, maximum=1.0),
        match_threshold=float(window.get("matchThreshold", 0.55)),
        gate_distance=float(window.get("gateDistance", 34.0)),
        max_segments=int(_clamp(payload.maxSegments, default=24, minimum=4, maximum=100)),
        # Conservar los clips de los saltos de cámara, incluso si no aparece
        # ningún candidato, para poder diagnosticar lo que entregó el NVR.
        keep_chunk_clips=True,
        case_name="person-tracking-leg",
        property_id=str(payload.propertyId or "").strip(),
        property_name=str(payload.propertyName or "").strip(),
    )

    job = JobState(
        job_id=new_job_id,
        created_at=now_iso(),
        updated_at=now_iso(),
        status="running",
        stage="prepare",
        detail=f"Continuando el rastreo en {params.camera_name or 'la siguiente camara'}...",
        progress=0.02,
        base_url=resolve_public_api_base(request),
        job_dir=new_job_dir,
    )
    with JOBS_LOCK:
        JOBS[new_job_id] = job
        persist_job_state(job)

    persist_person_tracking_retry_context(
        new_job_dir,
        params,
        reference_image_path=reference_path,
        roi=None,
        case_root_job_id=str(window.get("caseId") or job_id),
        inherited_positives=inherited_positives,
        inherited_negatives=list(window.get("negatives") or []),
    )

    background.add_task(
        run_person_tracking_job,
        job_id=new_job_id,
        params=params,
        reference_image_path=reference_path,
        roi=None,  # la referencia del caso ya viene recortada
        case_root_job_id=str(window.get("caseId") or job_id),
        inherited_positives=inherited_positives,
        inherited_negatives=list(window.get("negatives") or []),
    )

    return {
        "jobId": new_job_id,
        "caseId": window.get("caseId"),
        "parentJobId": job_id,
        "mode": "person_tracking",
        "cameraId": params.camera_id,
        "cameraName": params.camera_name,
        "direction": window.get("direction"),
        "windowMinutes": window.get("windowMinutes"),
        "handoffBufferMinutes": window.get("handoffBufferMinutes"),
        "anchorDt": window.get("anchorDt"),
        "anchorCameraName": window.get("anchorCameraName"),
        "startDt": start_dt.isoformat(timespec="seconds"),
        "endDt": end_dt.isoformat(timespec="seconds"),
        "inheritedPositives": len(inherited_positives),
        "referenceCount": 1 + len(inherited_positives),
    }


@router.get("/{job_id}/timeline")
def get_person_tracking_timeline(job_id: str) -> dict[str, Any]:
    """La ruta reconstruida del sujeto: los tramos confirmados en orden."""
    try:
        return get_case_timeline(job_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
