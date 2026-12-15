"""Orquestacion del modo Person Tracking.

Este servicio hace lo mismo que ``start_roi_interaction_search`` en cuanto a
forma (bucle de chunks, descarga por bloques, progreso incremental, resultados
parciales, cancelacion), pero el analisis lo delega al paquete
``person_tracking``.

Nada de lo que ya funcionaba se toca: se reutilizan los bridges, el job store,
el servicio de artifacts y el detector YOLO que ya estaba cargado.
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from .. import config as runtime_config
from ..core.job_store import (
    JOBS,
    JOBS_LOCK,
    JobState,
    job_cancel_requested,
    measure_job_phase,
    now_iso,
    persist_job_state,
    restore_job_from_directory,
    update_job,
    update_job_partial,
)
from ..core.vendor import normalize_vendor
from ..integrations.nvr_profiles import (
    load_backend_nvr_profile,
    load_nvr_profiles,
    pick_profile,
)
from ..investigation_api_engine import ensure_analysis_clip, extract_video_segment
from ..person_tracking.detector import detect_people_batch
from ..person_tracking.case_store import (
    CaseLeg,
    CaseState,
    ConfirmedSighting,
    create_case,
    load_case,
    update_case,
)
from ..person_tracking.gallery import ReferenceGallery
from ..person_tracking.scanner import Candidate, scan_clip_for_target
from ..schemas.person_tracking import PersonTrackingParams
from .artifact_service import artifact_url_for_media_path, artifact_url_for_path
from .download_service import _build_investigation_bridge, _download_investigation_clip


# Cuantos chunks seguidos pueden fallar la descarga antes de rendirse. Igual que
# en roi-interaction-search: un NVR puede no tener grabacion de un tramo, pero
# tres fallos seguidos casi siempre son credenciales o red.
MAX_CONSECUTIVE_DOWNLOAD_FAILURES = 3

# Cada bloque tiene sus propios reintentos. El contador de fallos consecutivos
# solo avanza despues de agotarlos, por lo que una caida breve del bridge no deja
# un hueco silencioso en la investigacion.
DOWNLOAD_ATTEMPTS_PER_BLOCK = 3
DOWNLOAD_RETRY_BACKOFF_SECONDS = (1.0, 3.0)
RETRY_CONTEXT_FILE = "retry_context.json"
SEGMENT_SEQUENCE_FILE = "segment_sequence.json"
MIN_EVIDENCE_CLIP_SECONDS = 8.0
MAX_EVIDENCE_CLIP_SECONDS = 18.0
EVIDENCE_CONTEXT_PAD_SECONDS = 3.0

# Calidad JPEG de la evidencia. La de OpenCV por defecto (95) pesa mucho para
# frames de 4MP; 92 es visualmente indistinguible y ~40% mas liviano.
JPEG_QUALITY = [int(cv2.IMWRITE_JPEG_QUALITY), 92]


# --------------------------------------------------------------------------
# Credenciales
# --------------------------------------------------------------------------

def resolve_nvr_credentials(
    *,
    nvr_id: str | None,
    nvr_name: str,
    vendor: str,
    host: str,
    http_port: int,
    sdk_port: int,
    username: str,
    password: str | None,
) -> tuple[str, str]:
    """Misma cascada que usa el resto del runtime: backend Java, luego perfiles locales."""
    resolved_user = (username or "").strip()
    resolved_pass = str(password if password is not None else "")

    backend_profile = load_backend_nvr_profile(nvr_id)
    if backend_profile:
        resolved_user = str(backend_profile.get("username") or resolved_user or "").strip()
        if backend_profile.get("password") is not None:
            resolved_pass = str(backend_profile.get("password"))

    if resolved_user and resolved_pass:
        return resolved_user, resolved_pass

    profile = pick_profile(
        profiles=load_nvr_profiles(),
        nvr_name=nvr_name,
        host=host,
        vendor=vendor,
        http_port=http_port,
        sdk_port=sdk_port,
    )
    if profile:
        resolved_user = str(profile.get("username", "")).strip() or resolved_user
        if not resolved_pass and profile.get("password") is not None:
            resolved_pass = str(profile.get("password"))

    return resolved_user, resolved_pass


def persist_person_tracking_retry_context(
    job_dir: Path,
    params: PersonTrackingParams,
    *,
    reference_image_path: Path,
    roi: dict[str, float] | None,
    case_root_job_id: str = "",
    inherited_positives: list[str] | None = None,
    inherited_negatives: list[str] | None = None,
) -> None:
    """Guarda lo necesario para reintentar sin persistir la clave del NVR."""
    payload = {
        "vendor": params.vendor,
        "host": params.host,
        "sdkPort": int(params.sdk_port),
        "httpPort": int(params.http_port),
        "nvrId": params.nvr_id,
        "nvrName": params.nvr_name,
        "username": params.username,
        "cameraId": params.camera_id,
        "cameraName": params.camera_name,
        "logicalChannel": int(params.logical_channel),
        "startDt": _dt_to_payload(params.start_dt),
        "endDt": _dt_to_payload(params.end_dt),
        "chunkMinutes": float(params.chunk_minutes),
        "coarseStepSeconds": float(params.coarse_step_seconds),
        "refineStepSeconds": float(params.refine_step_seconds),
        "matchThreshold": float(params.match_threshold),
        "gateDistance": float(params.gate_distance),
        "maxSegments": int(params.max_segments),
        "evidenceClipSeconds": float(params.evidence_clip_seconds),
        "keepChunkClips": bool(params.keep_chunk_clips),
        "caseName": params.case_name,
        "propertyId": params.property_id,
        "propertyName": params.property_name,
        "referenceImagePath": str(reference_image_path),
        "roi": roi,
        "caseRootJobId": case_root_job_id,
        "inheritedPositives": list(inherited_positives or []),
        "inheritedNegatives": list(inherited_negatives or []),
    }
    target = Path(job_dir) / "person_tracking" / RETRY_CONTEXT_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(target)


# --------------------------------------------------------------------------
# Referencia
# --------------------------------------------------------------------------

def build_gallery_from_reference(
    *,
    image_path: Path,
    roi: dict[str, float] | None,
    match_threshold: float,
    gate_distance: float,
    output_dir: Path,
    extra_positive_paths: list[str] | None = None,
    negative_paths: list[str] | None = None,
) -> tuple[ReferenceGallery, dict[str, Any]]:
    """Construye la galeria a partir de la imagen y el rectangulo del operador.

    Dos detalles que importan:

    1. El operador marca a ojo, casi siempre con margen de pasillo alrededor.
       Se corre YOLO sobre ese recorte para *ajustar la caja al cuerpo real*. Si
       el detector no encuentra a nadie ahi (persona muy chica, muy oscura), se
       usa el recorte tal cual en vez de fallar.
    2. Si no viene ROI se usa la imagen completa, asumiendo que el operador ya
       subio un recorte de la persona.
    """
    image = cv2.imread(str(image_path))
    if image is None or image.size == 0:
        raise ValueError(f"Could not read the reference image: {image_path}")

    height, width = image.shape[:2]
    if roi:
        x1 = max(0, int(round(float(roi["x"]) * width)))
        y1 = max(0, int(round(float(roi["y"]) * height)))
        x2 = min(width, int(round((float(roi["x"]) + float(roi["width"])) * width)))
        y2 = min(height, int(round((float(roi["y"]) + float(roi["height"])) * height)))
        crop = image[y1:y2, x1:x2] if (x2 > x1 and y2 > y1) else image
        source_box = [x1, y1, x2, y2]
    else:
        crop = image
        source_box = [0, 0, width, height]

    snapped = False
    refined = crop
    try:
        detections = detect_people_batch([crop], confidence=0.15)[0]
        if detections:
            best = max(detections, key=lambda d: float(d.get("confidence", 0.0) or 0.0))
            bx1, by1, bx2, by2 = [int(v) for v in best["bbox"]]
            if (bx2 - bx1) > 8 and (by2 - by1) > 16:
                refined = crop[by1:by2, bx1:bx2]
                snapped = True
                source_box = [
                    source_box[0] + bx1,
                    source_box[1] + by1,
                    source_box[0] + bx2,
                    source_box[1] + by2,
                ]
    except Exception:
        # Que el detector no este disponible no debe impedir arrancar: el
        # recorte del operador sigue siendo una referencia utilizable.
        refined = crop

    output_dir.mkdir(parents=True, exist_ok=True)
    reference_path = output_dir / "reference_person.jpg"
    cv2.imwrite(str(reference_path), refined, JPEG_QUALITY)

    gallery = ReferenceGallery(match_threshold=match_threshold, gate_distance=gate_distance)
    if not gallery.add_positive_crop(refined, source=str(reference_path), label="operador"):
        raise ValueError(
            "The person crop is too small to build a signature. "
            "Draw a larger rectangle around the person."
        )

    # Los recortes que el investigador ya confirmo en camaras anteriores. Esto
    # es lo que hace que la segunda camara sea mas facil que la primera: la
    # referencia deja de ser una foto y pasa a ser un conjunto de vistas reales
    # del sujeto bajo estas camaras y esta luz.
    inherited = 0
    for path in extra_positive_paths or []:
        crop = cv2.imread(str(path))
        if crop is not None and crop.size and gallery.add_positive_crop(crop, source=str(path), label="confirmado"):
            inherited += 1

    rejected = 0
    for path in negative_paths or []:
        crop = cv2.imread(str(path))
        if crop is not None and crop.size and gallery.add_negative_crop(crop, source=str(path), label="descartado"):
            rejected += 1

    return gallery, {
        "referencePath": str(reference_path),
        "sourceBox": source_box,
        "snappedToDetection": snapped,
        "cropSize": [int(refined.shape[1]), int(refined.shape[0])],
        "inheritedPositives": inherited,
        "inheritedNegatives": rejected,
    }


# --------------------------------------------------------------------------
# Evidencia
# --------------------------------------------------------------------------

def _is_degenerate_frame(frame: np.ndarray) -> bool:
    """Detecta un frame decodificado sin su frame de referencia.

    Los clips de NVR son H.264/H.265 con GOP largo. Si se salta directo a un
    frame P y el decodificador no tiene la referencia, OpenCV devuelve el
    *residuo*: un gris neutro uniforme donde solo se ve lo que se movia.

    Se reconoce sin ambiguedad: gris plano (desviacion casi nula), sin color
    (saturacion casi nula) y centrado exactamente en 128, que es el valor de
    "residuo cero".

    Medido sobre evidencia real del job 58682eb0...:

        frame roto  -> desviacion  4.9   saturacion  0.7   brillo 128.7
        frame bueno -> desviacion 51.2   saturacion 19.9   brillo 120.0

    Nota: el fallo depende del build de FFmpeg. En el contenedor de desarrollo
    los mismos saltos decodifican bien; en el macOS del operador salen grises, y
    FFmpeg lo dice explicitamente en su log ("Could not find ref with POC N /
    Error constructing the frame RPS"). Por eso la deteccion mira el resultado
    en vez de confiar en que el salto funciono.
    """
    if frame is None or frame.size == 0:
        return True
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if float(gray.std()) > 12.0:
        return False
    saturation = float(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)[:, :, 1].mean())
    return saturation < 4.0


def _decode_frame_at(capture: cv2.VideoCapture, target_index: int, fps: float) -> np.ndarray | None:
    """Devuelve el frame ``target_index`` correctamente decodificado.

    Primero intenta el salto directo, que es instantaneo y casi siempre sirve.
    Si lo que sale esta degenerado, retrocede unos segundos y decodifica hacia
    adelante con ``grab()``: eso reconstruye el estado de referencias del
    decodificador y garantiza una imagen real. Cuesta decodificar un par de
    segundos de video, y solo se paga en los pocos candidatos que se muestran.
    """
    target_index = max(0, int(target_index))

    capture.set(cv2.CAP_PROP_POS_FRAMES, target_index)
    ok, frame = capture.read()
    if ok and frame is not None and not _is_degenerate_frame(frame):
        return frame

    # Reconstruir referencias: arrancar antes del objetivo y avanzar decodificando.
    warmup = max(60, int(round(max(1.0, fps) * 3)))
    start = max(0, target_index - warmup)
    capture.set(cv2.CAP_PROP_POS_FRAMES, start)
    current = start
    while current < target_index:
        if not capture.grab():
            break
        current += 1
    ok, frame = capture.read()
    if ok and frame is not None and not _is_degenerate_frame(frame):
        return frame

    # Ultimo recurso: desde el inicio del clip.
    #
    # Si NI ASI sale limpio se devuelve None y el llamador no escribe ningun
    # frame. Eso es deliberado: es preferible que la ficha muestre solo el
    # recorte (que siempre viene bien, del barrido secuencial) a que muestre un
    # rectangulo gris que parece un fallo del sistema.
    if start > 0:
        capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        current = 0
        while current < target_index:
            if not capture.grab():
                return None
            current += 1
        ok, frame = capture.read()
        if ok and frame is not None and not _is_degenerate_frame(frame):
            return frame
    return None


def _draw_candidate(frame: np.ndarray, candidate: Candidate) -> np.ndarray:
    annotated = frame.copy()
    x1, y1, x2, y2 = [int(v) for v in candidate.bbox]
    cv2.rectangle(annotated, (x1, y1), (x2, y2), (72, 173, 255), 3)
    label = f"{candidate.score:.3f}"
    for color, thickness in (((18, 28, 40), 4), ((255, 230, 156), 2)):
        cv2.putText(
            annotated, label, (x1, max(24, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, thickness, cv2.LINE_AA,
        )
    return annotated


def materialize_candidate(
    *,
    candidate: Candidate,
    video_path: Path,
    output_dir: Path,
    index: int,
    evidence_clip_seconds: float,
) -> dict[str, str]:
    """Guarda recorte, frame anotado y microclip de un candidato.

    Solo se llama sobre los candidatos que se van a mostrar, no sobre todos:
    escribir a disco y cortar video es caro comparado con el resto del scoring.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    base = f"seg_{index:03d}_score_{candidate.score:.3f}"
    paths: dict[str, str] = {}

    if candidate.crop is not None and candidate.crop.size:
        crop_path = output_dir / f"{base}_crop.jpg"
        cv2.imwrite(str(crop_path), candidate.crop, JPEG_QUALITY)
        paths["crop_path"] = str(crop_path)

    # El frame anotado se re-decodifica del clip, y ahi estaba el problema del
    # "frame gris": el salto directo puede caer en un frame P sin referencias.
    # El recorte no lo sufria porque venia del barrido secuencial.
    capture = cv2.VideoCapture(str(video_path))
    if capture.isOpened():
        try:
            fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0) or 20.0
            frame = _decode_frame_at(capture, int(candidate.frame_index), fps)
            if frame is not None:
                frame_path = output_dir / f"{base}_frame.jpg"
                cv2.imwrite(str(frame_path), _draw_candidate(frame, candidate), JPEG_QUALITY)
                paths["frame_path"] = str(frame_path)
        finally:
            capture.release()

    try:
        source_duration = 0.0
        capture = cv2.VideoCapture(str(video_path))
        if capture.isOpened():
            fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
            frames = float(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
            if fps > 0 and frames > 0:
                source_duration = frames / fps
        capture.release()

        first_seconds = max(0.0, float(candidate.first_seconds or 0.0))
        last_seconds = max(first_seconds, float(candidate.last_seconds or first_seconds))
        candidate_span = max(0.0, last_seconds - first_seconds)
        requested_clip_seconds = float(evidence_clip_seconds or 0.0)
        clip_duration = min(
            MAX_EVIDENCE_CLIP_SECONDS,
            max(
                MIN_EVIDENCE_CLIP_SECONDS,
                requested_clip_seconds,
                candidate_span + (EVIDENCE_CONTEXT_PAD_SECONDS * 2.0),
            ),
        )
        # Para evidencia del reporte necesitamos el momento confirmado, no una
        # ventana amplia que pueda incluir pasillos vacios antes/despues. Si el
        # tracklet dura 0-1s, igual damos contexto real alrededor del instante
        # confirmado para que el video sea util al revisar el reporte.
        center_seconds = first_seconds + ((last_seconds - first_seconds) / 2.0)
        start_seconds = max(0.0, center_seconds - (clip_duration / 2.0))
        end_seconds = start_seconds + clip_duration
        if source_duration > 0 and end_seconds > source_duration:
            end_seconds = source_duration
            start_seconds = max(0.0, end_seconds - clip_duration)
        clip_path = extract_video_segment(
            source_video=video_path,
            output_video=output_dir / f"{base}_clip.mp4",
            start_seconds=start_seconds,
            end_seconds=end_seconds,
        )
        paths["clip_path"] = str(clip_path)
        paths["source_video_path"] = str(video_path)
        paths["clip_start_seconds"] = f"{start_seconds:.3f}"
        paths["clip_end_seconds"] = f"{end_seconds:.3f}"
    except Exception:
        # Un microclip que no se pudo cortar no invalida la evidencia: el frame
        # anotado y el recorte siguen ahi.
        pass

    return paths


# --------------------------------------------------------------------------
# Job
# --------------------------------------------------------------------------

def _dt_to_payload(value: datetime) -> str:
    return value.isoformat(timespec="seconds")


def _requested_windows(params: PersonTrackingParams) -> list[tuple[datetime, datetime]]:
    windows: list[tuple[datetime, datetime]] = []
    for item in params.retry_windows or []:
        if not isinstance(item, dict):
            continue
        try:
            start = datetime.fromisoformat(str(item.get("startDt") or "").replace("Z", ""))
            end = datetime.fromisoformat(str(item.get("endDt") or "").replace("Z", ""))
        except Exception:
            continue
        if end > start:
            windows.append((start, end))
    return windows or [(params.start_dt, params.end_dt)]


def _segment_sequence(segments: list[dict[str, Any]]) -> int:
    """Mayor secuencia usada, incluso si la lista visible fue truncada."""
    highest = 0
    for item in segments:
        raw = str(item.get("segmentId") or "")
        try:
            highest = max(highest, int(raw.rsplit("-", 1)[-1]))
        except Exception:
            continue
    return highest


def _load_segment_sequence(root: Path, segments: list[dict[str, Any]], summary: dict[str, Any]) -> int:
    """Recupera el contador sin depender de los candidatos retenidos."""
    values = [_segment_sequence(segments), int(summary.get("segmentSequence", 0) or 0)]
    try:
        raw = json.loads((root / SEGMENT_SEQUENCE_FILE).read_text(encoding="utf-8"))
        values.append(int(raw.get("lastSequence", 0) or 0))
    except Exception:
        pass
    return max(values)


def _persist_segment_sequence(root: Path, sequence: int) -> None:
    """Reserva una secuencia antes de escribir evidencia para impedir reuso."""
    path = root / SEGMENT_SEQUENCE_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps({"lastSequence": int(sequence), "updatedAt": now_iso()}, indent=2),
        encoding="utf-8",
    )
    tmp.replace(path)


def _save_internal_segments(root: Path, segments: list[dict[str, Any]]) -> None:
    """Checkpoint atomico para sobrevivir a un reinicio a mitad del barrido."""
    try:
        path = root / "segments_internal.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(segments, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
    except Exception:
        pass


def _cancelable_backoff(job_id: str, seconds: float) -> None:
    deadline = time.monotonic() + max(0.0, seconds)
    while time.monotonic() < deadline:
        if job_cancel_requested(job_id):
            return
        time.sleep(min(0.25, max(0.0, deadline - time.monotonic())))


def run_person_tracking_job(
    *,
    job_id: str,
    params: PersonTrackingParams,
    reference_image_path: Path,
    roi: dict[str, float] | None,
    case_root_job_id: str = "",
    inherited_positives: list[str] | None = None,
    inherited_negatives: list[str] | None = None,
    resume_existing: bool = False,
) -> None:
    """Cuerpo del job. Se ejecuta en background.

    ``case_root_job_id`` vacio = este job ABRE un caso nuevo. Con valor, este job
    es una camara mas del caso ya abierto, y hereda la galeria de recortes que el
    investigador confirmo en las camaras anteriores.
    """
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
        job_dir = job.job_dir

    vendor = normalize_vendor(params.vendor)
    root = job_dir / "person_tracking"
    downloads_dir = root / "downloads"
    evidence_dir = root / "evidence"
    root.mkdir(parents=True, exist_ok=True)

    segments: list[dict[str, Any]] = _load_internal_segments(job_dir) if resume_existing else []
    with JOBS_LOCK:
        previous_result = dict(job.result or job.partial_result or {}) if resume_existing else {}
    previous_summary = previous_result.get("summary") if isinstance(previous_result.get("summary"), dict) else {}
    candidate_sequence = _load_segment_sequence(root, segments, previous_summary)
    scan_stats: dict[str, Any] = (
        dict(previous_result.get("scanStats") or {})
        if isinstance(previous_result.get("scanStats"), dict)
        else {}
    )
    base_chunks_processed = int(previous_summary.get("chunksProcessed", 0) or 0)
    chunks_processed = 0
    chunks_failed = 0
    processed_blocks: list[dict[str, Any]] = list(previous_summary.get("processedBlocks") or [])
    failed_blocks: list[dict[str, Any]] = []
    last_error = ""
    started_at = time.perf_counter()

    limitations = [
        "Candidates are AI suggestions and require human review; the system does not assert identity.",
        "Very common clothing, low light, occlusion or an overhead angle all reduce accuracy.",
        "Cross-camera tracking is driven by the investigator choosing the next camera.",
    ]

    try:
        update_job(job_id, stage="reference", detail="Preparing the person reference...", progress=0.03)
        gallery, reference_info = build_gallery_from_reference(
            image_path=reference_image_path,
            roi=roi,
            match_threshold=params.match_threshold,
            gate_distance=params.gate_distance,
            output_dir=root / "reference",
            extra_positive_paths=inherited_positives,
            negative_paths=inherited_negatives,
        )

        # El caso debe existir antes de que termine el análisis: la consola
        # permite preparar el siguiente salto mientras el job sigue activo.
        _register_case_leg(
            job_id=job_id,
            job_dir=job_dir,
            params=params,
            case_root_job_id=case_root_job_id,
            reference_path=reference_info.get("referencePath", ""),
            gallery=gallery,
        )

        bridge = _build_investigation_bridge(vendor, downloads_dir)
        requested_windows = _requested_windows(params)
        total_seconds = max(
            1.0,
            sum(max(0.0, (end - start).total_seconds()) for start, end in requested_windows),
        )
        chunk_delta = timedelta(minutes=float(params.chunk_minutes))
        prior_blocks = [*processed_blocks, *(previous_summary.get("failedBlocks") or [])]
        chunk_index = max(
            (int(item.get("chunkIndex", 0) or 0) for item in [*segments, *prior_blocks]),
            default=0,
        )
        consecutive_failures = 0
        completed_seconds = 0.0

        for window_start, window_end in requested_windows:
            cursor = window_start
            while cursor < window_end:
                if job_cancel_requested(job_id):
                    break

                chunk_index += 1
                chunk_start = cursor
                chunk_end = min(window_end, cursor + chunk_delta)
                chunk_seconds = max(0.0, (chunk_end - chunk_start).total_seconds())
                ratio_start = max(0.0, completed_seconds / total_seconds)
                ratio_end = max(0.0, (completed_seconds + chunk_seconds) / total_seconds)

                update_job(
                    job_id,
                    stage="download",
                    detail=(
                        f"Bloque {chunk_index}: descargando {_dt_to_payload(chunk_start)} a "
                        f"{_dt_to_payload(chunk_end)}. Candidatos: {len(segments)}"
                    ),
                    progress=0.05 + (0.88 * ratio_start),
                )

                chunk_dir = downloads_dir / f"chunk_{chunk_index:04d}"
                chunk_dir.mkdir(parents=True, exist_ok=True)

                clip_path: Path | None = None
                attempt_errors: list[dict[str, Any]] = []
                for attempt in range(1, DOWNLOAD_ATTEMPTS_PER_BLOCK + 1):
                    try:
                        with measure_job_phase(
                            job_id, "person_track_download",
                            vendor=vendor, chunk=chunk_index, attempt=attempt,
                            requestedSeconds=round(chunk_seconds, 2),
                        ):
                            clip_result = _download_investigation_clip(
                                vendor=vendor,
                                bridge=bridge,
                                host=params.host,
                                sdk_port=int(params.sdk_port),
                                username=params.username,
                                password=params.password,
                                logical_channel=int(params.logical_channel),
                                start_dt=chunk_start,
                                end_dt=chunk_end,
                                local_target_dir=chunk_dir,
                                nvr_id=params.nvr_id,
                                nvr_name=params.nvr_name,
                                camera_id=params.camera_id,
                                camera_name=params.camera_name,
                                progress_callback=lambda stage, detail: update_job(
                                    job_id, stage=stage, detail=detail
                                ),
                            )
                        # El escaner solo necesita un clip que OpenCV pueda leer.
                        # La conversion para navegador se reserva para microclips.
                        clip_path = ensure_analysis_clip(
                            Path(clip_result["final_local_path"]), output_dir=chunk_dir
                        )
                        break
                    except Exception as exc:
                        last_error = str(exc)
                        attempt_errors.append({
                            "attempt": attempt,
                            "error": last_error,
                            "at": now_iso(),
                        })
                        if attempt < DOWNLOAD_ATTEMPTS_PER_BLOCK and not job_cancel_requested(job_id):
                            delay = DOWNLOAD_RETRY_BACKOFF_SECONDS[
                                min(attempt - 1, len(DOWNLOAD_RETRY_BACKOFF_SECONDS) - 1)
                            ]
                            update_job(
                                job_id,
                                stage="download_retry",
                                detail=(
                                    f"Block {chunk_index} download failed (attempt {attempt}/"
                                    f"{DOWNLOAD_ATTEMPTS_PER_BLOCK}). Retrying in {delay:.0f}s: {exc}"
                                ),
                                progress=0.05 + (0.88 * ratio_start),
                            )
                            _cancelable_backoff(job_id, delay)

                if job_cancel_requested(job_id):
                    break

                if clip_path is None:
                    chunks_failed += 1
                    consecutive_failures += 1
                    failed_block = {
                        "chunkIndex": chunk_index,
                        "startDt": _dt_to_payload(chunk_start),
                        "endDt": _dt_to_payload(chunk_end),
                        "attempts": len(attempt_errors),
                        "error": last_error,
                        "attemptLog": attempt_errors,
                    }
                    failed_blocks.append(failed_block)
                    update_job_partial(
                        job_id,
                        {
                            "mode": "person_tracking",
                            "segments": _public_segments(job_id, segments),
                            "summary": {
                                "chunksProcessed": base_chunks_processed + chunks_processed,
                                "chunksFailed": chunks_failed,
                                "processedBlocks": processed_blocks,
                                "failedBlocks": failed_blocks,
                                "segmentsFound": len(segments),
                                "segmentSequence": candidate_sequence,
                                "matchThreshold": gallery.match_threshold,
                            },
                            "scanStats": scan_stats,
                            "caseId": case_root_job_id or job_id,
                            "isCaseRoot": not case_root_job_id,
                        },
                    )
                    update_job(
                        job_id,
                        stage="download_failed",
                        detail=(
                            f"Block {chunk_index} could not be downloaded after "
                            f"{len(attempt_errors)} attempt(s): {last_error}"
                        ),
                        progress=0.05 + (0.88 * ratio_end),
                    )
                    if consecutive_failures >= MAX_CONSECUTIVE_DOWNLOAD_FAILURES:
                        raise RuntimeError(
                            f"{consecutive_failures} blocks in a row failed to download. Last error: {last_error}"
                        )
                    completed_seconds += chunk_seconds
                    cursor = chunk_end
                    continue

                consecutive_failures = 0

                def chunk_progress(stage: str, detail: str, ratio: float) -> None:
                    span = ratio_end - ratio_start
                    update_job(
                        job_id,
                        stage=stage,
                        detail=f"Bloque {chunk_index}: {detail}. Candidatos: {len(segments)}",
                        progress=0.05 + (0.88 * (ratio_start + span * max(0.0, min(1.0, ratio)))),
                    )

                with measure_job_phase(job_id, "person_track_scan", chunk=chunk_index):
                    scan = scan_clip_for_target(
                        video_path=clip_path,
                        gallery=gallery,
                        coarse_step_seconds=params.coarse_step_seconds,
                        refine_step_seconds=params.refine_step_seconds,
                        stage_label="person_track",
                        on_progress=chunk_progress,
                        should_cancel=lambda: job_cancel_requested(job_id),
                    )

                chunks_processed += 1

                # Acumular las estadisticas del escaneo. Sin esto, diagnosticar por
                # que un job encontro poco obliga a adivinar: en el job d02c170c...
                # hubo que deducir que el refinamiento habia devuelto cero porque no
                # quedaba registrado en ningun lado.
                chunk_stats = scan.get("stats") or {}
                for key, value in chunk_stats.items():
                    # decodeSavedRatio es una proporcion, no un contador: sumarla
                    # entre bloques da valores sin sentido (>1). Se recalcula al
                    # final desde los totales.
                    if key == "decodeSavedRatio":
                        continue
                    if isinstance(value, (int, float)) and not isinstance(value, bool):
                        scan_stats[key] = round(float(scan_stats.get(key, 0.0)) + float(value), 3)
                scan_stats["coarseCandidates"] = int(scan_stats.get("coarseCandidates", 0)) + int(scan.get("coarseCandidates", 0))
                scan_stats["promisingCandidates"] = int(scan_stats.get("promisingCandidates", 0)) + int(scan.get("promisingCandidates", 0))
                scan_stats["refinedCandidates"] = int(scan_stats.get("refinedCandidates", 0)) + int(scan.get("refinedCandidates", 0))
                scan_stats["refineWindows"] = int(scan_stats.get("refineWindows", 0)) + len(scan.get("refineWindows") or [])

                chunk_candidates: list[Candidate] = scan.get("candidates") or []
                kept_any = False

                for candidate in chunk_candidates:
                    # Nunca depende del tamaño de ``segments``: esa lista se recorta
                    # a max_segments y antes podia volver a generar seg-025.
                    candidate_sequence += 1
                    _persist_segment_sequence(root, candidate_sequence)
                    index = candidate_sequence
                    artifacts = materialize_candidate(
                        candidate=candidate,
                        video_path=clip_path,
                        output_dir=evidence_dir / f"chunk_{chunk_index:04d}",
                        index=index,
                        evidence_clip_seconds=params.evidence_clip_seconds,
                    )
                    kept_any = True
                    segments.append(
                        {
                            "segmentId": f"seg-{index:03d}",
                            "cameraId": params.camera_id,
                            "cameraName": params.camera_name,
                            "logicalChannel": int(params.logical_channel),
                            "score": round(float(candidate.score), 4),
                            "rawScore": round(float(candidate.raw_score), 4),
                            "gateDistance": round(float(candidate.gate_distance), 2),
                            "startDt": _dt_to_payload(chunk_start + timedelta(seconds=candidate.first_seconds)),
                            "endDt": _dt_to_payload(chunk_start + timedelta(seconds=candidate.last_seconds)),
                            "durationSeconds": round(max(0.0, candidate.last_seconds - candidate.first_seconds), 2),
                            "offsetSeconds": round(float(candidate.first_seconds), 2),
                            "hitCount": int(candidate.hit_count),
                            "isMatch": bool(candidate.score >= gallery.match_threshold),
                            "chunkIndex": chunk_index,
                            "bbox": [int(v) for v in candidate.bbox],
                            "_cropPath": artifacts.get("crop_path", ""),
                            "_framePath": artifacts.get("frame_path", ""),
                            "_clipPath": artifacts.get("clip_path", ""),
                            "_sourceVideoPath": artifacts.get("source_video_path", str(clip_path)),
                            "_clipStartSeconds": artifacts.get("clip_start_seconds", ""),
                            "_clipEndSeconds": artifacts.get("clip_end_seconds", ""),
                        }
                    )

                segments.sort(key=lambda item: (-float(item["score"]), str(item["startDt"])))
                del segments[params.max_segments :]
                _save_internal_segments(root, segments)

                processed_blocks.append({
                    "chunkIndex": chunk_index,
                    "startDt": _dt_to_payload(chunk_start),
                    "endDt": _dt_to_payload(chunk_end),
                })

                update_job_partial(
                    job_id,
                    {
                        "mode": "person_tracking",
                        "segments": _public_segments(job_id, segments),
                        "summary": {
                            "chunksProcessed": base_chunks_processed + chunks_processed,
                            "chunksFailed": chunks_failed,
                            "processedBlocks": processed_blocks,
                            "failedBlocks": failed_blocks,
                            "segmentsFound": len(segments),
                            "segmentSequence": candidate_sequence,
                            "matchThreshold": gallery.match_threshold,
                        },
                        "scanStats": scan_stats,
                        "caseId": case_root_job_id or job_id,
                        "isCaseRoot": not case_root_job_id,
                    },
                )

                # Un bloque sin nada util no merece ocupar disco: pueden ser horas
                # de video por investigacion.
                if not kept_any and not params.keep_chunk_clips:
                    _cleanup_dir(chunk_dir)

                completed_seconds += chunk_seconds
                cursor = chunk_end

            if job_cancel_requested(job_id):
                break

        # Contadores enteros como enteros, y la proporcion recalculada desde los
        # totales acumulados en vez de sumada bloque a bloque.
        for key in (
            "framesTotal", "framesSampled", "framesDecoded", "detections",
            "tracklets", "trackletsGatedOut", "trackletsScored", "seekFallbacks",
        ):
            if key in scan_stats:
                scan_stats[key] = int(scan_stats[key])
        frames_total = int(scan_stats.get("framesTotal", 0) or 0)
        if frames_total > 0:
            scan_stats["decodeSavedRatio"] = round(
                1.0 - (int(scan_stats.get("framesDecoded", 0) or 0) / frames_total), 4
            )

        result = {
            "mode": "person_tracking",
            "segments": _public_segments(job_id, segments),
            "reference": reference_info,
            "gallery": gallery.to_payload(),
            "summary": {
                "cameraId": params.camera_id,
                "cameraName": params.camera_name,
                "logicalChannel": int(params.logical_channel),
                "startDt": _dt_to_payload(params.start_dt),
                "endDt": _dt_to_payload(params.end_dt),
                "chunkMinutes": float(params.chunk_minutes),
                "chunksProcessed": base_chunks_processed + chunks_processed,
                "chunksFailed": chunks_failed,
                "processedBlocks": processed_blocks,
                "failedBlocks": failed_blocks,
                "segmentsFound": len(segments),
                "segmentSequence": candidate_sequence,
                "matchesFound": sum(1 for item in segments if item.get("isMatch")),
                "matchThreshold": gallery.match_threshold,
                "coarseStepSeconds": params.coarse_step_seconds,
                "refineStepSeconds": params.refine_step_seconds,
                "elapsedSeconds": round(time.perf_counter() - started_at, 2),
                "lastError": last_error,
                "limitations": limitations,
            },
            # Diagnostico del barrido: cuantos frames se decodificaron, cuantos
            # tracklets se armaron, cuantos murieron en el filtro barato y
            # cuanto costo cada etapa. Es lo que permite saber si un resultado
            # pobre viene del algoritmo, de la descarga o del video.
            "scanStats": scan_stats,
            "caseId": case_root_job_id or job_id,
            "isCaseRoot": not case_root_job_id,
        }

        # Los segmentos CON sus rutas de disco. El payload publico las quita
        # (solo salen URLs), pero el endpoint de confirmacion necesita el
        # recorte real para meterlo en la galeria.
        _save_internal_segments(root, segments)

        _register_case_leg(
            job_id=job_id,
            job_dir=job_dir,
            params=params,
            case_root_job_id=case_root_job_id,
            reference_path=reference_info.get("referencePath", ""),
            gallery=gallery,
        )

        with JOBS_LOCK:
            job = JOBS.get(job_id)
            if job:
                cancelled = job.cancel_requested
                completed_with_warnings = bool(failed_blocks) and not cancelled
                job.status = (
                    "cancelled" if cancelled
                    else "completed_with_warnings" if completed_with_warnings
                    else "done"
                )
                job.stage = (
                    "cancelled" if cancelled
                    else "complete_with_warnings" if completed_with_warnings
                    else "complete"
                )
                job.detail = (
                    "Search cancelled. The candidates found so far are kept."
                    if cancelled
                    else (
                        f"Search complete with {len(failed_blocks)} failed block(s). "
                        "Retry only those blocks before closing the investigation."
                        if completed_with_warnings
                        else f"Search complete. {len(segments)} candidate(s) to review."
                    )
                )
                job.progress = 1.0
                job.result = result
                job.partial_result = result
                job.updated_at = now_iso()
                persist_job_state(job)

    except Exception as exc:
        with JOBS_LOCK:
            job = JOBS.get(job_id)
            if job:
                job.status = "error"
                job.stage = "error"
                job.detail = "The person search failed."
                job.error = str(exc)
                job.progress = min(float(job.progress or 0.0), 0.99)
                job.updated_at = now_iso()
                persist_job_state(job)


def _cleanup_dir(path: Path) -> None:
    try:
        for child in path.rglob("*"):
            if child.is_file():
                child.unlink(missing_ok=True)
    except Exception:
        pass


def _public_segments(job_id: str, segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convierte rutas locales en URLs servibles por el navegador."""
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if not job:
        return []

    public: list[dict[str, Any]] = []
    for item in segments:
        clean = {key: value for key, value in item.items() if not key.startswith("_")}
        clean["cropUrl"] = artifact_url_for_path(job, item.get("_cropPath"))
        clean["frameUrl"] = artifact_url_for_path(job, item.get("_framePath"))
        clean["clipUrl"] = artifact_url_for_media_path(job, item.get("_clipPath"))
        public.append(clean)
    return public


def _job_for_case_artifacts(job_id: str) -> JobState | None:
    """Carga un job aunque el runtime haya reiniciado, para resolver URLs."""
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if job is not None:
        return job
    candidate_dir = runtime_config.OUTPUT_DIR / "api_jobs" / job_id
    if not candidate_dir.exists():
        return None
    return restore_job_from_directory(candidate_dir, mark_interrupted=False)


def _append_unique(values: list[str], value: str) -> None:
    clean = str(value or "").strip()
    if clean and clean not in values:
        values.append(clean)


def _display_camera_name(item: dict[str, Any] | CaseLeg | ConfirmedSighting) -> str:
    if isinstance(item, dict):
        return str(item.get("cameraName") or item.get("cameraId") or "camara").strip()
    return str(item.camera_name or item.camera_id or "camara").strip()


def _display_time(value: str) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", ""))
        return parsed.strftime("%H:%M:%S")
    except Exception:
        if "T" in raw:
            return raw.split("T", 1)[1][:8]
        return raw[:8]


def _case_timeline_with_evidence(state: CaseState) -> list[dict[str, Any]]:
    timeline: list[dict[str, Any]] = []
    for sighting in sorted(state.confirmed, key=lambda item: str(item.start_dt or item.end_dt)):
        item = sighting.to_payload()
        job = _job_for_case_artifacts(sighting.job_id)
        if job is not None:
            item["cropUrl"] = artifact_url_for_path(job, sighting.crop_path)
            item["frameUrl"] = artifact_url_for_path(job, sighting.frame_path)
            item["clipUrl"] = artifact_url_for_media_path(job, sighting.clip_path)
        timeline.append(item)
    return timeline


def _case_legs_with_job_status(state: CaseState) -> list[dict[str, Any]]:
    legs: list[dict[str, Any]] = []
    for leg in state.legs:
        payload = leg.to_payload()
        job = _job_for_case_artifacts(leg.job_id)
        result: dict[str, Any] = {}
        if job is not None:
            result = dict(job.result or job.partial_result or {})
            payload["status"] = job.status
            payload["stage"] = job.stage
        summary = result.get("summary") if isinstance(result.get("summary"), dict) else {}
        if summary:
            payload["segmentsFound"] = int(summary.get("segmentsFound", 0) or 0)
            payload["matchesFound"] = int(summary.get("matchesFound", 0) or 0)
            payload["chunksProcessed"] = int(summary.get("chunksProcessed", 0) or 0)
            payload["chunksFailed"] = int(summary.get("chunksFailed", 0) or 0)
        legs.append(payload)
    return legs


def _case_evidence_package(state: CaseState, timeline: list[dict[str, Any]]) -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    image_urls: list[str] = []
    video_urls: list[str] = []

    for index, item in enumerate(timeline, start=1):
        evidence_item = {
            "kind": "confirmed_sighting",
            "order": index,
            "jobId": item.get("jobId"),
            "segmentId": item.get("segmentId"),
            "cameraName": item.get("cameraName"),
            "startDt": item.get("startDt"),
            "endDt": item.get("endDt"),
            "score": item.get("score"),
            "cropUrl": item.get("cropUrl", ""),
            "frameUrl": item.get("frameUrl", ""),
            "clipUrl": item.get("clipUrl", ""),
        }
        items.append(evidence_item)
        _append_unique(image_urls, str(item.get("frameUrl") or ""))
        _append_unique(image_urls, str(item.get("cropUrl") or ""))
        _append_unique(video_urls, str(item.get("clipUrl") or ""))

    # Tambien exponer los mejores candidatos por camara. Si una camara tuvo
    # hallazgos no confirmados, el AI Investigator puede mencionarlos como
    # evidencia revisada sin convertirlos en hechos confirmados.
    seen_candidates = {
        (str(item.get("jobId") or ""), str(item.get("segmentId") or ""))
        for item in timeline
    }
    for leg in state.legs:
        job = _job_for_case_artifacts(leg.job_id)
        if job is None:
            continue
        result = dict(job.result or job.partial_result or {})
        segments = result.get("segments") if isinstance(result.get("segments"), list) else []
        ranked = sorted(
            [segment for segment in segments if isinstance(segment, dict)],
            key=lambda segment: (
                0 if str(segment.get("reviewState") or "") == "confirmed" else 1,
                -float(segment.get("score") or 0.0),
                str(segment.get("startDt") or ""),
            ),
        )
        for segment in ranked[:3]:
            key = (leg.job_id, str(segment.get("segmentId") or ""))
            if key in seen_candidates:
                continue
            evidence_item = {
                "kind": "candidate_sighting",
                "jobId": leg.job_id,
                "segmentId": segment.get("segmentId"),
                "cameraName": segment.get("cameraName") or leg.camera_name,
                "startDt": segment.get("startDt"),
                "endDt": segment.get("endDt"),
                "score": segment.get("score"),
                "reviewState": segment.get("reviewState") or "pending",
                "isMatch": bool(segment.get("isMatch")),
                "cropUrl": segment.get("cropUrl", ""),
                "frameUrl": segment.get("frameUrl", ""),
                "clipUrl": segment.get("clipUrl", ""),
            }
            items.append(evidence_item)
            _append_unique(image_urls, str(segment.get("frameUrl") or ""))
            _append_unique(image_urls, str(segment.get("cropUrl") or ""))

    return {
        "items": items,
        "imageUrls": image_urls,
        "videoUrls": video_urls,
        "imageCount": len(image_urls),
        "videoCount": len(video_urls),
    }


def _case_report_text(state: CaseState, timeline: list[dict[str, Any]], legs: list[dict[str, Any]]) -> str:
    if not timeline:
        camera_names = ", ".join(_display_camera_name(leg) for leg in legs if _display_camera_name(leg))
        return (
            "Se realizo una revision de seguimiento de persona mediante las camaras "
            f"{camera_names or 'seleccionadas'}, quedando pendiente la confirmacion "
            "de un avistamiento para cerrar la ruta del sujeto."
        )

    first = timeline[0]
    last = timeline[-1]
    camera_names = []
    for item in timeline:
        name = _display_camera_name(item)
        if name and name not in camera_names:
            camera_names.append(name)
    reviewed_names = []
    for leg in legs:
        name = _display_camera_name(leg)
        if name and name not in reviewed_names:
            reviewed_names.append(name)

    lines = [
        (
            "Durante la revision de seguimiento de persona, se confirmo la presencia "
            f"del sujeto en la camara {_display_camera_name(first)} a las "
            f"{_display_time(str(first.get('startDt') or ''))}."
        )
    ]
    if len(timeline) > 1:
        lines.append(
            "Posteriormente, se dio seguimiento al mismo sujeto por las camaras "
            f"{', '.join(camera_names)}, hasta su ultima ubicacion confirmada en "
            f"{_display_camera_name(last)} entre las "
            f"{_display_time(str(last.get('startDt') or ''))} y "
            f"{_display_time(str(last.get('endDt') or last.get('startDt') or ''))}."
        )
    lines.append(
        "La revision consolida las evidencias seleccionadas de cada camara analizada"
        f"{' (' + ', '.join(reviewed_names) + ')' if reviewed_names else ''}, "
        "incluyendo capturas, recortes del sujeto y clips relevantes para sustentar "
        "la ruta completa del seguimiento."
    )
    lines.append(
        "Este texto debe complementarse con las notas del reporte pendiente del "
        "monitor, manteniendo la cronologia completa y sin limitar la redaccion a "
        "la ultima camara revisada."
    )
    return " ".join(lines)


def build_case_report_package(job_id: str) -> dict[str, Any] | None:
    """Paquete listo para que el AI Investigator redacte un reporte completo."""
    try:
        _job_dir, case_id, root_dir = _resolve_case_dirs(job_id)
    except LookupError:
        return None
    state = load_case(root_dir)
    if state is None:
        return None

    timeline = _case_timeline_with_evidence(state)
    legs = _case_legs_with_job_status(state)
    evidence = _case_evidence_package(state, timeline)
    cameras_confirmed = []
    for item in timeline:
        name = _display_camera_name(item)
        if name and name not in cameras_confirmed:
            cameras_confirmed.append(name)

    return {
        "caseId": case_id,
        "rootJobId": state.root_job_id,
        "sourceJobId": job_id,
        "confirmedCount": len(timeline),
        "reviewedCameraCount": len(legs),
        "confirmedCameraCount": len(cameras_confirmed),
        "firstSeenAt": timeline[0].get("startDt") if timeline else "",
        "lastSeenAt": timeline[-1].get("endDt") if timeline else "",
        "gallery": state.to_payload().get("gallery", {}),
        "timeline": timeline,
        "legs": legs,
        "evidence": evidence,
        "draftSpanish": _case_report_text(state, timeline, legs),
        "aiInvestigatorInstructions": [
            "Usar las notas del reporte pendiente como contexto principal del incidente.",
            "Combinar la cronologia confirmada de todas las camaras; no redactar solo con el ultimo job.",
            "Incluir las primeras evidencias disponibles y la ultima ubicacion confirmada del sujeto.",
            "Distinguir hallazgos confirmados por el investigador de candidatos pendientes.",
            "Redactar en espanol operativo, con estilo de reporte de seguridad y orden cronologico.",
        ],
    }


def refresh_person_tracking_case_payload(job_id: str, *, persist: bool = False) -> dict[str, Any] | None:
    """Actualiza el resultado publico de un job con el caso consolidado."""
    package = build_case_report_package(job_id)
    if not package:
        return None

    case_payload = {
        "caseId": package["caseId"],
        "rootJobId": package["rootJobId"],
        "legs": package["legs"],
        "timeline": package["timeline"],
        "gallery": package.get("gallery", {}),
        "confirmedCount": package["confirmedCount"],
    }

    job = _job_for_case_artifacts(job_id)
    if job is None:
        return None
    changed_payload: dict[str, Any] | None = None
    with JOBS_LOCK:
        current = JOBS.get(job_id) or job
        target = current.result if isinstance(current.result, dict) else current.partial_result
        if not isinstance(target, dict):
            return None
        target["case"] = case_payload
        target["reportPackage"] = package
        changed_payload = target
        current.updated_at = now_iso()
        if persist:
            persist_job_state(current)
    return changed_payload


def sync_person_tracking_case_jobs(case_id: str) -> None:
    """Refresca todos los jobs de un caso despues de una confirmacion."""
    root_dir = runtime_config.OUTPUT_DIR / "api_jobs" / case_id
    state = load_case(root_dir)
    if state is None:
        return
    job_ids = {case_id, *(leg.job_id for leg in state.legs)}
    for candidate_job_id in job_ids:
        refresh_person_tracking_case_payload(candidate_job_id, persist=True)


# --------------------------------------------------------------------------
# Caso: confirmacion, siguiente camara y linea de tiempo
# --------------------------------------------------------------------------

def _resolve_case_dirs(job_id: str) -> tuple[Path, str, Path]:
    """Devuelve (carpeta del job, caseId, carpeta del job raiz del caso)."""
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise LookupError("Job not found")
        job_dir = job.job_dir
        result = dict(job.result or job.partial_result or {})

    case_id = str(result.get("caseId") or "")
    if not case_id:
        context_path = job_dir / "person_tracking" / "retry_context.json"
        try:
            context = json.loads(context_path.read_text(encoding="utf-8"))
            case_id = str(context.get("caseRootJobId") or "")
        except Exception:
            pass
    case_id = case_id or job_id
    if case_id == job_id:
        return job_dir, case_id, job_dir

    with JOBS_LOCK:
        root_job = JOBS.get(case_id)
    if root_job is not None:
        return job_dir, case_id, root_job.job_dir
    # El job raiz ya no esta en memoria. Todos los jobs viven como hermanos bajo
    # la misma carpeta, asi que la ruta se puede deducir.
    return job_dir, case_id, job_dir.parent / case_id


def _register_case_leg(
    *,
    job_id: str,
    job_dir: Path,
    params: PersonTrackingParams,
    case_root_job_id: str,
    reference_path: str,
    gallery: ReferenceGallery,
) -> None:
    """Abre el caso (primer job) o registra esta camara como un tramo mas."""
    leg = CaseLeg(
        job_id=job_id,
        camera_id=params.camera_id,
        camera_name=params.camera_name,
        logical_channel=int(params.logical_channel),
        start_dt=_dt_to_payload(params.start_dt),
        end_dt=_dt_to_payload(params.end_dt),
        created_at=now_iso(),
    )
    try:
        if not case_root_job_id:
            if load_case(job_dir) is not None:
                def keep_existing_root(state: CaseState) -> None:
                    if not any(existing.job_id == job_id for existing in state.legs):
                        state.legs.append(leg)

                update_case(job_dir, keep_existing_root, now=now_iso())
                return
            create_case(
                root_job_dir=job_dir,
                root_job_id=job_id,
                reference_path=reference_path,
                match_threshold=float(gallery.match_threshold),
                gate_distance=float(gallery.gate_distance),
                leg=leg,
                now=now_iso(),
                positive_paths=[
                    str(entry.source)
                    for entry in getattr(gallery, "positives", [])
                    if str(getattr(entry, "source", "") or "").strip()
                ],
            )
            return

        root_dir = job_dir.parent / case_root_job_id
        with JOBS_LOCK:
            root_job = JOBS.get(case_root_job_id)
        if root_job is not None:
            root_dir = root_job.job_dir

        def mutate(state: CaseState) -> None:
            if not any(existing.job_id == job_id for existing in state.legs):
                state.legs.append(leg)

        update_case(root_dir, mutate, now=now_iso())
    except Exception:
        # El caso es una comodidad para el seguimiento entre camaras. Si falla
        # su persistencia, el job en si sigue siendo valido y no debe romperse.
        pass


def _load_internal_segments(job_dir: Path) -> list[dict[str, Any]]:
    path = job_dir / "person_tracking" / "segments_internal.json"
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _video_duration_seconds(path: Path) -> float:
    if not path.exists():
        return 0.0
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            return 0.0
        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        frames = float(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        return (frames / fps) if fps > 0 and frames > 0 else 0.0
    finally:
        capture.release()


def _clip_is_usable(path_value: str, *, minimum_seconds: float = 3.0) -> bool:
    path = Path(str(path_value or ""))
    if not path.exists():
        return False
    try:
        if path.stat().st_size < 1024:
            return False
    except Exception:
        return False
    return _video_duration_seconds(path) >= minimum_seconds


def _repair_candidate_clip(target: dict[str, Any]) -> str:
    """Regenera el clip de evidencia si esta ausente o demasiado corto.

    El reporte se alimenta de los clips confirmados; por eso una confirmacion
    nunca debe quedar apuntando a un MP4 de 1s o vacio si todavia tenemos el
    clip base descargado para ese bloque.
    """
    current_clip = str(target.get("_clipPath") or "")
    if _clip_is_usable(current_clip):
        return current_clip

    source_path = Path(str(target.get("_sourceVideoPath") or ""))
    if not source_path.exists():
        return current_clip

    try:
        start_seconds = float(target.get("_clipStartSeconds") or "")
        end_seconds = float(target.get("_clipEndSeconds") or "")
    except Exception:
        try:
            offset = max(0.0, float(target.get("offsetSeconds") or 0.0))
        except Exception:
            offset = 0.0
        start_seconds = max(0.0, offset - (MIN_EVIDENCE_CLIP_SECONDS / 2.0))
        end_seconds = start_seconds + MIN_EVIDENCE_CLIP_SECONDS

    source_duration = _video_duration_seconds(source_path)
    requested = min(
        MAX_EVIDENCE_CLIP_SECONDS,
        max(MIN_EVIDENCE_CLIP_SECONDS, end_seconds - start_seconds),
    )
    center = start_seconds + max(0.0, end_seconds - start_seconds) / 2.0
    repaired_start = max(0.0, center - (requested / 2.0))
    repaired_end = repaired_start + requested
    if source_duration > 0 and repaired_end > source_duration:
        repaired_end = source_duration
        repaired_start = max(0.0, repaired_end - requested)

    output_dir = Path(current_clip).parent if current_clip else (source_path.parent / "evidence")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"{Path(current_clip).stem or str(target.get('segmentId') or 'confirmed')}_confirmed_clip.mp4"
    try:
        repaired = extract_video_segment(
            source_video=source_path,
            output_video=output_path,
            start_seconds=repaired_start,
            end_seconds=repaired_end,
        )
    except Exception:
        return current_clip

    if _clip_is_usable(str(repaired)):
        target["_clipPath"] = str(repaired)
        target["_clipStartSeconds"] = f"{repaired_start:.3f}"
        target["_clipEndSeconds"] = f"{repaired_end:.3f}"
        return str(repaired)
    return current_clip


def _gallery_from_case(state: CaseState) -> ReferenceGallery:
    gallery = ReferenceGallery(
        match_threshold=float(state.match_threshold),
        gate_distance=float(state.gate_distance),
    )
    for path in state.positives:
        crop = cv2.imread(str(path))
        if crop is not None and crop.size:
            gallery.add_positive_crop(crop, source=str(path))
    for path in state.negatives:
        crop = cv2.imread(str(path))
        if crop is not None and crop.size:
            gallery.add_negative_crop(crop, source=str(path))
    return gallery


def confirm_segment(*, job_id: str, segment_id: str, decision: str) -> dict[str, Any]:
    """El investigador dice si un candidato es el sujeto o no.

    Tres efectos, y el tercero es el que importa de verdad:

    1. el recorte entra a la galeria como positivo o como negativo duro;
    2. el umbral se recalibra con la distribucion de lo confirmado vs lo
       descartado, en vez de quedarse en el valor fijo del formulario;
    3. **los candidatos que quedan se vuelven a scorear con la galeria nueva**,
       sin volver a descargar ni a analizar nada. Los recortes ya estan en
       disco, asi que re-scorear son milisegundos.
    """
    normalized = str(decision or "").strip().lower()
    if normalized not in ("match", "reject"):
        raise ValueError("decision debe ser 'match' o 'reject'.")

    job_dir, case_id, root_dir = _resolve_case_dirs(job_id)
    internal = _load_internal_segments(job_dir)
    target = next((item for item in internal if str(item.get("segmentId")) == segment_id), None)
    if target is None:
        raise LookupError(f"Segment {segment_id} not found in job {job_id}.")

    crop_path = str(target.get("_cropPath") or "")
    if not crop_path or not Path(crop_path).exists():
        raise LookupError("That candidate crop is no longer on disk.")
    if normalized == "match":
        _repair_candidate_clip(target)

    def mutate(state: CaseState) -> None:
        # Un cambio de opinion tiene que poder deshacerse: si el mismo recorte
        # estaba en la lista contraria, se saca de ahi primero.
        state.positives = [p for p in state.positives if p != crop_path]
        state.negatives = [p for p in state.negatives if p != crop_path]
        state.confirmed = [
            c for c in state.confirmed
            if not (c.job_id == job_id and c.segment_id == segment_id)
        ]

        if normalized == "match":
            state.positives.append(crop_path)
            state.confirmed.append(
                ConfirmedSighting(
                    job_id=job_id,
                    segment_id=segment_id,
                    camera_id=str(target.get("cameraId") or ""),
                    camera_name=str(target.get("cameraName") or ""),
                    logical_channel=int(target.get("logicalChannel") or 0),
                    start_dt=str(target.get("startDt") or ""),
                    end_dt=str(target.get("endDt") or ""),
                    score=float(target.get("score") or 0.0),
                    crop_path=crop_path,
                    frame_path=str(target.get("_framePath") or ""),
                    clip_path=str(target.get("_clipPath") or ""),
                    confirmed_at=now_iso(),
                )
            )
        else:
            state.negatives.append(crop_path)

        # Recalibrar el umbral con lo que el investigador lleva decidido.
        confirmed_scores = [float(c.score) for c in state.confirmed]
        rejected_scores = [
            float(item.get("score") or 0.0)
            for item in internal
            if str(item.get("_cropPath") or "") in set(state.negatives)
        ]
        probe = ReferenceGallery(
            match_threshold=float(state.match_threshold),
            gate_distance=float(state.gate_distance),
        )
        state.match_threshold = probe.recalibrate_threshold(confirmed_scores, rejected_scores)

    state = update_case(root_dir, mutate, now=now_iso())
    if state is None:
        raise LookupError("Could not find the case attached to this job.")

    # Re-scorear lo que queda con la galeria enriquecida.
    gallery = _gallery_from_case(state)
    confirmed_ids = {(c.job_id, c.segment_id) for c in state.confirmed}
    rejected_paths = set(state.negatives)

    for item in internal:
        item_crop = str(item.get("_cropPath") or "")
        key = (job_id, str(item.get("segmentId")))
        if key in confirmed_ids:
            item["reviewState"] = "confirmed"
            continue
        if item_crop in rejected_paths:
            item["reviewState"] = "rejected"
            continue
        item["reviewState"] = "pending"
        crop = cv2.imread(item_crop) if item_crop else None
        if crop is None or not crop.size:
            continue
        signature = gallery.encoder.encode(crop)
        if signature is None:
            continue
        rescored = gallery.score(signature)
        item["score"] = float(rescored.score)
        item["rawScore"] = float(rescored.raw_score)
        item["gateDistance"] = float(rescored.gate_distance)
        item["isMatch"] = bool(rescored.score >= gallery.match_threshold)

    internal.sort(
        key=lambda i: (
            0 if i.get("reviewState") == "confirmed" else 1,
            -float(i.get("score") or 0.0),
            str(i.get("startDt") or ""),
        )
    )
    try:
        (job_dir / "person_tracking" / "segments_internal.json").write_text(
            json.dumps(internal, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    except Exception:
        pass

    public = _public_segments(job_id, internal)

    # Dejar el resultado del job al dia para que el polling de la UI lo vea.
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if job and isinstance(job.result, dict):
            job.result["segments"] = public
            job.result["case"] = state.to_payload()
            summary = job.result.get("summary")
            if isinstance(summary, dict):
                summary["matchThreshold"] = state.match_threshold
                summary["matchesFound"] = sum(1 for item in public if item.get("isMatch"))
            job.updated_at = now_iso()
            persist_job_state(job)

    sync_person_tracking_case_jobs(case_id)

    return {
        "ok": True,
        "jobId": job_id,
        "caseId": case_id,
        "decision": normalized,
        "segmentId": segment_id,
        "segments": public,
        "case": state.to_payload(),
    }


def suggest_next_window(
    *,
    job_id: str,
    direction: str = "after",
    window_minutes: float = 10.0,
    lead_seconds: float = 5.0,
    handoff_buffer_minutes: float = 4.0,
) -> dict[str, Any]:
    """Ventana de tiempo propuesta para la siguiente camara.

    Se calcula desde el ultimo avistamiento confirmado. ``direction``:

    * ``after``  -> a donde fue (por defecto);
    * ``before`` -> de donde venia, que es igual de valido en una
      investigacion;
    * ``around`` -> ambos lados, cuando no se sabe el sentido de la marcha.

    Los NVR y las camaras no siempre tienen el mismo reloj. Por eso, además del
    rango elegido por el investigador, se agrega ``handoff_buffer_minutes`` al
    lado contrario del trayecto: una persona que fisicamente venia del pasillo
    puede tener una hora posterior en el OSD de esa camara. El margen también
    cubre unos minutos de transito real entre vistas.
    """
    _job_dir, case_id, root_dir = _resolve_case_dirs(job_id)
    state = load_case(root_dir)
    if state is None:
        raise LookupError("Could not find the case attached to this job.")

    sighting = state.last_sighting if direction != "before" else state.first_sighting
    if sighting is None:
        raise LookupError(
            "No confirmed sighting yet. Confirm the person on this camera first "
            "so the next one can be proposed."
        )

    span = timedelta(minutes=max(1.0, float(window_minutes)))
    lead = timedelta(seconds=max(0.0, float(lead_seconds)))
    buffer = timedelta(minutes=max(0.0, min(30.0, float(handoff_buffer_minutes))))
    anchor_text = sighting.end_dt or sighting.start_dt
    anchor = datetime.fromisoformat(str(anchor_text).replace("Z", ""))

    if direction == "before":
        start_dt = datetime.fromisoformat(str(sighting.start_dt).replace("Z", "")) - span
        end_dt = datetime.fromisoformat(str(sighting.start_dt).replace("Z", "")) + lead + buffer
    elif direction == "around":
        start_dt, end_dt = anchor - span - buffer, anchor + span + buffer
    else:
        start_dt, end_dt = anchor - lead - buffer, anchor + span

    return {
        "caseId": case_id,
        "direction": direction,
        "windowMinutes": round(span.total_seconds() / 60.0, 2),
        "handoffBufferMinutes": round(buffer.total_seconds() / 60.0, 2),
        "anchorSegmentId": sighting.segment_id,
        "anchorCameraName": sighting.camera_name,
        "anchorDt": anchor_text,
        "startDt": _dt_to_payload(start_dt),
        "endDt": _dt_to_payload(end_dt),
        "startDtObj": start_dt,
        "endDtObj": end_dt,
        "positives": list(state.positives),
        "negatives": list(state.negatives),
        "referencePath": state.reference_path,
        "matchThreshold": float(state.match_threshold),
        "gateDistance": float(state.gate_distance),
    }


def get_case_timeline(job_id: str) -> dict[str, Any]:
    """La ruta reconstruida del sujeto, en orden cronologico."""
    _job_dir, case_id, root_dir = _resolve_case_dirs(job_id)
    state = load_case(root_dir)
    if state is None:
        return {"caseId": case_id, "timeline": [], "legs": [], "confirmedCount": 0}

    payload = state.to_payload()
    # Anexar las URLs de evidencia de cada avistamiento confirmado.
    by_key = {(c.job_id, c.segment_id): c for c in state.confirmed}
    enriched: list[dict[str, Any]] = []
    for item in payload.get("timeline", []):
        sighting = by_key.get((str(item.get("jobId")), str(item.get("segmentId"))))
        if sighting is None:
            enriched.append(item)
            continue
        with JOBS_LOCK:
            leg_job = JOBS.get(sighting.job_id)
        if leg_job is not None:
            item["cropUrl"] = artifact_url_for_path(leg_job, sighting.crop_path)
            item["frameUrl"] = artifact_url_for_path(leg_job, sighting.frame_path)
            item["clipUrl"] = artifact_url_for_media_path(leg_job, sighting.clip_path)
        enriched.append(item)
    payload["timeline"] = enriched
    return payload
