from __future__ import annotations

import json
import logging
import threading
import time
import uuid
from datetime import datetime, timedelta
import os
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import cv2
import numpy as np
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from . import config as runtime_config
from .controllers.artifact_controller import router as artifact_router
from .controllers.bridge_controller import router as bridge_router
from .controllers.health_controller import router as health_router
from .controllers.job_controller import router as job_router
from .controllers.person_tracking_controller import router as person_tracking_router
from .core.job_store import (
    JOBS,
    JOBS_LOCK,
    JobState,
    job_cancel_requested as _job_cancel_requested,
    measure_job_phase as _measure_job_phase,
    now_iso as _now_iso,
    persist_job_state as _persist_job_state,
    record_job_metric as _record_job_metric,
    update_job as _update_job,
    update_job_partial as _update_job_partial,
    cleanup_expired_jobs as _cleanup_expired_jobs,
    restore_jobs as _restore_jobs,
)
from .core.vendor import normalize_vendor as _normalize_vendor
from .bridges.dahua import (
    DahuaRemoteBridgeSettings,
)
from .bridges.hikvision import (
    HikvisionBridgeSettings,
    download_clip_via_bridge,
)
from .investigation_api_engine import (
    _prefer_native_clip_variant,
    ensure_analysis_clip,
    ensure_openable_clip,
    extract_video_segment,
    format_seconds,
    probe_static_object_clip,
    quick_scan_clip,
    run_deep_analysis,
)
from .event_monitor.api import register_event_monitor
from .integrations.nvr_profiles import (
    load_backend_nvr_profile as _load_backend_nvr_profile,
    load_backend_nvr_profile_by_hint as _load_backend_nvr_profile_by_hint,
    load_nvr_profiles as _load_nvr_profiles,
    pick_profile as _pick_profile,
)
from .schemas.requests import DeepSearchRequest, TrackPersonRequest
from .services.artifact_service import (
    artifact_url as _artifact_url,
    artifact_url_for_openable_video_path as _artifact_url_for_openable_video_path,
    artifact_url_for_path as _artifact_url_for_path,
    artifact_url_for_media_path as _artifact_url_for_media_path,
    convert_report_paths as _convert_report_paths,
    enrich_path_url as _enrich_path_url,
    resolve_public_api_base as _resolve_public_api_base,
    rewrite_paths_to_urls as _rewrite_paths_to_urls,
)
from .services.download_service import (
    _build_investigation_bridge,
    _download_dahua_investigation_clip,
    _download_investigation_clip,
)
from .services.live_preview_service import make_live_preview_callback as _make_live_preview_callback
from .services.person_detection_service import (
    _scan_clip_for_person_candidates,
    _scan_clip_for_person_references,
    _scan_clip_for_roi_interactions,
)


class _ProbeDownloadError(Exception):
    """No se pudo bajar el microclip de una sonda, con todo el contexto.

    El operador necesita saber QUE momento no se pudo bajar y QUE respondio el
    equipo, no solo que "fallo el descubrimiento". Este error carga eso para que
    el handler final arme un mensaje util y la UI pueda mostrarlo.
    """

    def __init__(self, *, label: str, channel: int, attempts: list[dict[str, Any]]) -> None:
        self.label = label
        self.channel = channel
        self.attempts = attempts
        last_error = attempts[-1].get("error", "") if attempts else ""
        super().__init__(last_error or "Could not download the microclip.")


class _JobCancelled(Exception):
    """El investigador pidio cancelar; no es un fallo.

    Se lanza desde dentro del barrido para salir de cualquier profundidad de
    bucle sin arrastrar banderas, y se atrapa por separado de Exception para
    que el job termine en "cancelled" y no en "error".
    """


OUTPUT_ROOT = runtime_config.OUTPUT_DIR / "api_jobs"
STATIC_DISCOVERY_DEFAULT_MICROCLIP_SECONDS = 8.0
STATIC_DISCOVERY_MAX_MICROCLIP_SECONDS = 30.0
# Reintentos de descarga por sonda. Un fallo transitorio se resuelve repitiendo
# el mismo instante; un hueco de grabacion no, y por eso el tercer intento se
# corre unos segundos hacia adentro del rango. El presupuesto es por job.
STATIC_PROBE_RETRY_BUDGET = 8
STATIC_PROBE_RETRY_NUDGE_SECONDS = 20.0
STATIC_DISCOVERY_MIN_TARGET_WINDOW_SECONDS = 30.0
STATIC_DISCOVERY_MAX_ITERATIONS = 24
STATIC_DISCOVERY_MAX_SAFE_CANDIDATE_WINDOW_SECONDS = max(
    STATIC_DISCOVERY_MIN_TARGET_WINDOW_SECONDS,
    float(os.getenv("STATIC_DISCOVERY_MAX_SAFE_CANDIDATE_WINDOW_SECONDS", "600") or 600),
)
STATIC_DISCOVERY_MIN_ROI_AREA = 0.0025
STATIC_DISCOVERY_MAX_ROI_AREA = 0.80
FIRST_APPEARANCE_MAX_INITIAL_CLIP_SECONDS = max(
    60.0,
    float(os.getenv("FIRST_APPEARANCE_MAX_INITIAL_CLIP_SECONDS", "300") or 300),
)
DEEP_PERSON_DETECTION_FRAME_STEP = max(
    1,
    int(float(os.getenv("INNOVA_DEEP_PERSON_DETECTION_FRAME_STEP", "3") or 3)),
)
DEEP_SAVE_ANNOTATED_VIDEO = str(os.getenv("INNOVA_DEEP_SAVE_ANNOTATED_VIDEO", "0")).lower() in {
    "1",
    "true",
    "yes",
    "on",
}


def _latest_searchable_moment() -> datetime:
    """Limite superior del rango que el operador puede pedir.

    El reloj que importa es el del NVR, no el del runtime: el operador escribe
    la hora del sitio. Como todavia no le preguntamos su zona al equipo, damos
    margen para cualquier zona horaria del mundo. Ver config.FUTURE_RANGE_TOLERANCE_HOURS.
    """
    return datetime.now() + timedelta(hours=runtime_config.FUTURE_RANGE_TOLERANCE_HOURS)


def _parse_iso_dt(value: str) -> datetime:
    raw = str(value or "").strip()
    if not raw:
        raise ValueError("Empty date.")
    raw = raw.replace("Z", "+00:00")
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is not None:
        dt = dt.astimezone().replace(tzinfo=None)
    return dt


ENGINE_LOCK = threading.Lock()
LOGGER = logging.getLogger(__name__)
RETENTION_SWEEP_INTERVAL_SECONDS = 6 * 60 * 60
_RETENTION_STOP = threading.Event()
_retention_thread: threading.Thread | None = None


def _enrich_deep_matches(deep_report: dict[str, Any], *, deep_start: float) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    matches = deep_report.get("matches") or []
    if not isinstance(matches, list) or not matches:
        return [], None

    enriched: list[dict[str, Any]] = []
    for match in matches:
        if not isinstance(match, dict):
            continue
        absolute_seconds = deep_start + float(match.get("timestamp_seconds", 0.0) or 0.0)
        next_match = dict(match)
        next_match["absolute_seconds"] = round(absolute_seconds, 2)
        next_match["absolute_label"] = format_seconds(absolute_seconds)
        enriched.append(next_match)

    if not enriched:
        return [], None

    def match_time(item: dict[str, Any]) -> float:
        return float(item.get("absolute_seconds", 0.0) or 0.0)

    def match_score(item: dict[str, Any]) -> float:
        return float(item.get("score", 0.0) or 0.0)

    def nearby_people(item: dict[str, Any]) -> int:
        return int(item.get("nearby_person_count", item.get("nearbyPersonCount", 0)) or 0)

    def visible_people(item: dict[str, Any]) -> int:
        return int(item.get("person_count", item.get("personCount", 0)) or 0)

    nearby_matches = [item for item in enriched if nearby_people(item) > 0]
    visible_matches = [item for item in enriched if visible_people(item) > 0]
    preferred_pool = nearby_matches or visible_matches or enriched
    first_match = min(preferred_pool, key=lambda item: (match_time(item), -match_score(item)))
    return enriched, first_match


def _build_object_moment_clip_payload(
    *,
    deep_segment_path: Path,
    window_start_seconds: float,
    window_end_seconds: float,
    first_match: dict[str, Any] | None,
) -> dict[str, Any]:
    if isinstance(first_match, dict):
        clip_path = str(first_match.get("clip_path") or "").strip()
        if clip_path and Path(clip_path).exists():
            absolute_seconds = float(
                first_match.get("absolute_seconds", first_match.get("timestamp_seconds", window_start_seconds)) or 0.0
            )
            return {
                "path": clip_path,
                "start_seconds": round(max(0.0, absolute_seconds - runtime_config.EVIDENCE_CLIP_SECONDS_BEFORE), 2),
                "end_seconds": round(absolute_seconds + runtime_config.EVIDENCE_CLIP_SECONDS_AFTER, 2),
                "source": "best_match_clip",
            }

    return {
        "path": str(deep_segment_path),
        "start_seconds": round(float(window_start_seconds), 2),
        "end_seconds": round(float(window_end_seconds), 2),
        "source": "deep_window",
    }


def _pick_hit_from_result(
    result_payload: dict[str, Any],
    *,
    selected_hit_index: int | None = None,
    selected_absolute_seconds: float | None = None,
) -> dict[str, Any] | None:
    refine_report = result_payload.get("refine_report") or {}
    refine_hits = refine_report.get("top_hits") or []
    if isinstance(refine_hits, list) and refine_hits:
        if selected_hit_index is not None and 0 <= int(selected_hit_index) < len(refine_hits):
            selected = refine_hits[int(selected_hit_index)]
            if isinstance(selected, dict):
                return selected
        if selected_absolute_seconds is not None:
            candidates = [item for item in refine_hits if isinstance(item, dict)]
            if candidates:
                return min(
                    candidates,
                    key=lambda item: abs(
                        float(item.get("absolute_seconds", item.get("timestamp_seconds", 0.0)) or 0.0)
                        - float(selected_absolute_seconds)
                    ),
                )
    refined_first = result_payload.get("refined_first")
    if isinstance(refined_first, dict):
        return refined_first
    earliest = refine_report.get("earliest_hit")
    if isinstance(earliest, dict):
        return earliest
    static_hits = _collect_static_discovery_hits(result_payload)
    if static_hits:
        if selected_hit_index is not None and 0 <= int(selected_hit_index) < len(static_hits):
            return static_hits[int(selected_hit_index)]
        if selected_absolute_seconds is not None:
            return min(
                static_hits,
                key=lambda item: abs(float(item.get("absolute_seconds", 0.0) or 0.0) - float(selected_absolute_seconds)),
            )
        transition_hit = _build_static_transition_hit_from_result(result_payload)
        if transition_hit:
            return transition_hit
        return static_hits[0]
    return None


def _safe_float(value: Any, default: float | None = None) -> float | None:
    try:
        return float(value)
    except Exception:
        return default


def _parse_optional_dt(value: Any) -> datetime | None:
    raw = str(value or "").strip()
    if not raw:
        return None
    try:
        return _parse_iso_dt(raw)
    except Exception:
        return None


def _static_candidate_window_from_result(result_payload: dict[str, Any]) -> dict[str, Any] | None:
    static_discovery = result_payload.get("static_discovery")
    if isinstance(static_discovery, dict) and isinstance(static_discovery.get("candidateWindow"), dict):
        return dict(static_discovery.get("candidateWindow") or {})
    if isinstance(result_payload.get("candidateWindow"), dict):
        return dict(result_payload.get("candidateWindow") or {})
    return None


def _build_static_transition_hit_from_result(result_payload: dict[str, Any]) -> dict[str, Any] | None:
    candidate_window = _static_candidate_window_from_result(result_payload)
    if not isinstance(candidate_window, dict):
        return None

    post_check = candidate_window.get("postAppearanceCheck")
    transition_hit = _build_static_hit_from_check(post_check) if isinstance(post_check, dict) else None
    start_offset = _safe_float(candidate_window.get("startOffsetSeconds"))
    end_offset = _safe_float(candidate_window.get("endOffsetSeconds"))
    if transition_hit is None:
        transition_hit = {}
    if start_offset is not None and end_offset is not None and end_offset >= start_offset:
        transition_hit["absolute_seconds"] = round((start_offset + end_offset) / 2.0, 2)
        transition_hit["transition_start_seconds"] = round(start_offset, 2)
        transition_hit["transition_end_seconds"] = round(end_offset, 2)
    elif "absolute_seconds" not in transition_hit:
        return None
    transition_hit["static_candidate_window"] = candidate_window
    transition_hit["static_check_label"] = transition_hit.get("static_check_label") or "candidate_window"
    return transition_hit


def _resolve_job_artifact_path(job: JobState, value: Any) -> Path | None:
    raw = str(value or "").strip()
    if not raw:
        return None
    try:
        direct = Path(raw)
        if direct.exists():
            return direct
    except Exception:
        pass

    marker = f"/api/investigation/artifacts/{job.job_id}/"
    marker_index = raw.find(marker)
    if marker_index < 0:
        return None
    relative_part = raw[marker_index + len(marker) :].split("?", 1)[0].split("#", 1)[0]
    relative_part = unquote(relative_part).strip("/")
    if not relative_part:
        return None
    candidate = (job.job_dir / relative_part).resolve()
    try:
        job_root = job.job_dir.resolve()
        if candidate != job_root and job_root not in candidate.parents:
            return None
    except Exception:
        return None
    return candidate if candidate.exists() else None


def _build_static_hit_from_check(check: dict[str, Any]) -> dict[str, Any] | None:
    if not isinstance(check, dict):
        return None
    probe = check.get("probe") if isinstance(check.get("probe"), dict) else {}
    best_hit = probe.get("best_hit") if isinstance(probe.get("best_hit"), dict) else {}
    clip = check.get("clip") if isinstance(check.get("clip"), dict) else {}
    probe_window = check.get("probeWindow") if isinstance(check.get("probeWindow"), dict) else {}

    timestamp_seconds = _safe_float(best_hit.get("timestamp_seconds"), 0.0) or 0.0
    clip_start_offset = _safe_float(probe_window.get("startOffsetSeconds"))
    if clip_start_offset is None:
        check_offset = _safe_float(check.get("offsetSeconds"))
        clip_duration = _safe_float(clip.get("duration_seconds"), 0.0) or 0.0
        if check_offset is not None:
            clip_start_offset = max(0.0, check_offset - (clip_duration / 2.0))

    absolute_seconds = _safe_float(best_hit.get("absolute_seconds"))
    if absolute_seconds is None:
        absolute_seconds = _safe_float(check.get("absoluteSeconds"))
    if absolute_seconds is None and clip_start_offset is not None:
        absolute_seconds = clip_start_offset + timestamp_seconds
    if absolute_seconds is None:
        absolute_seconds = _safe_float(check.get("offsetSeconds"), 0.0) or 0.0

    return {
        **best_hit,
        "score": _safe_float(best_hit.get("score"), _safe_float(check.get("score"), 0.0)) or 0.0,
        "absolute_seconds": round(float(absolute_seconds), 2),
        "timestamp_seconds": round(float(timestamp_seconds), 2),
        "timestamp_label": best_hit.get("timestamp_label") or check.get("timestamp") or "",
        "static_check_index": check.get("index"),
        "static_check_label": check.get("label"),
        "clip": clip,
        "probeWindow": probe_window,
    }


def _collect_static_discovery_hits(result_payload: dict[str, Any]) -> list[dict[str, Any]]:
    static_discovery = result_payload.get("static_discovery")
    if not isinstance(static_discovery, dict):
        return []
    checks = static_discovery.get("checks")
    if not isinstance(checks, list):
        return []
    hits: list[dict[str, Any]] = []
    for check in checks:
        hit = _build_static_hit_from_check(check)
        if isinstance(hit, dict):
            hits.append(hit)
    hits.sort(
        key=lambda item: (
            -float(item.get("score", 0.0) or 0.0),
            float(item.get("absolute_seconds", 0.0) or 0.0),
        )
    )
    return hits


def _pick_static_check_from_result(
    result_payload: dict[str, Any],
    *,
    selected_check_index: int | None = None,
    selected_hit_index: int | None = None,
    selected_absolute_seconds: float | None = None,
) -> dict[str, Any] | None:
    static_discovery = result_payload.get("static_discovery")
    if not isinstance(static_discovery, dict):
        return None
    checks = [check for check in static_discovery.get("checks", []) if isinstance(check, dict)]
    if not checks:
        return None

    if selected_check_index is not None:
        for check in checks:
            try:
                if int(check.get("index")) == int(selected_check_index):
                    return check
            except Exception:
                continue

    if selected_hit_index is not None:
        static_hits = _collect_static_discovery_hits(result_payload)
        if 0 <= int(selected_hit_index) < len(static_hits):
            target_index = static_hits[int(selected_hit_index)].get("static_check_index")
            if target_index is not None:
                for check in checks:
                    try:
                        if int(check.get("index")) == int(target_index):
                            return check
                    except Exception:
                        continue

    if selected_absolute_seconds is not None:
        with_offsets = []
        for check in checks:
            hit = _build_static_hit_from_check(check)
            if isinstance(hit, dict):
                with_offsets.append((check, abs(float(hit.get("absolute_seconds", 0.0) or 0.0) - float(selected_absolute_seconds))))
        if with_offsets:
            with_offsets.sort(key=lambda item: item[1])
            return with_offsets[0][0]

    ranked = sorted(
        checks,
        key=lambda check: (
            not bool(check.get("present")),
            -float(check.get("combinedScore", check.get("score", 0.0)) or 0.0),
        ),
    )
    return ranked[0] if ranked else None


def _get_static_source_context(result_payload: dict[str, Any]) -> dict[str, Any] | None:
    direct = result_payload.get("investigation_context")
    if isinstance(direct, dict):
        return direct
    static_discovery = result_payload.get("static_discovery")
    if isinstance(static_discovery, dict):
        nested = static_discovery.get("source_context")
        if isinstance(nested, dict):
            return nested
    return None


def _resolve_nvr_credentials(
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
    resolved_user = (username or "").strip()
    resolved_pass = str(password if password is not None else "")

    backend_profile = _load_backend_nvr_profile(nvr_id)
    if backend_profile:
        resolved_user = str(backend_profile.get("username") or resolved_user or "").strip()
        resolved_pass = str(
            backend_profile.get("password") if backend_profile.get("password") is not None else resolved_pass
        )

    if resolved_user and resolved_pass:
        return resolved_user, resolved_pass

    profiles = _load_nvr_profiles()
    profile = _pick_profile(
        profiles=profiles,
        nvr_name=nvr_name,
        host=host,
        vendor=vendor,
        http_port=http_port,
        sdk_port=sdk_port,
    )
    if profile:
        resolved_user = str(profile.get("username", "")).strip() or resolved_user
        if not resolved_pass:
            resolved_pass = str(profile.get("password", "") if profile.get("password", "") is not None else "")

    return resolved_user, resolved_pass


def _dt_to_payload(dt: datetime) -> str:
    return dt.isoformat(timespec="seconds")


def _offset_seconds(base_dt: datetime, value_dt: datetime) -> float:
    return round(max(0.0, (value_dt - base_dt).total_seconds()), 2)


def _clamp_float(value: Any, *, default: float, min_value: float, max_value: float) -> float:
    try:
        numeric = float(value)
    except Exception:
        numeric = default
    if numeric != numeric:
        numeric = default
    return max(min_value, min(max_value, numeric))


def _parse_static_discovery_roi(raw_roi: str | None) -> dict[str, float] | None:
    raw = str(raw_roi or "").strip()
    if not raw:
        return None

    def read_number(payload: dict[str, Any], *keys: str) -> float | None:
        for key in keys:
            value = payload.get(key)
            if value is not None:
                return float(value)
        return None

    try:
        parsed: Any
        if raw.startswith("{") or raw.startswith("["):
            parsed = json.loads(raw)
        else:
            parsed = [float(part.strip()) for part in raw.replace(";", ",").split(",") if part.strip()]

        if isinstance(parsed, list):
            if len(parsed) != 4:
                raise ValueError("La ROI debe tener 4 valores: x,y,width,height.")
            x, y, width, height = [float(value) for value in parsed]
        elif isinstance(parsed, dict):
            if isinstance(parsed.get("roi"), dict):
                parsed = parsed["roi"]
            x = read_number(parsed, "x", "left")
            y = read_number(parsed, "y", "top")
            width = read_number(parsed, "width", "w")
            height = read_number(parsed, "height", "h")
            if width is None and read_number(parsed, "right") is not None and x is not None:
                width = float(read_number(parsed, "right") or 0.0) - x
            if height is None and read_number(parsed, "bottom") is not None and y is not None:
                height = float(read_number(parsed, "bottom") or 0.0) - y
            if x is None or y is None or width is None or height is None:
                raise ValueError("La ROI JSON debe incluir x,y,width,height o left,top,right,bottom.")
        else:
            raise ValueError("Unsupported ROI format.")
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Invalid ROI: {exc}") from exc

    values = [x, y, width, height]
    if any(value != value for value in values):
        raise ValueError("La ROI contiene valores NaN.")
    if x < 0.0 or y < 0.0 or width <= 0.0 or height <= 0.0:
        raise ValueError("La ROI debe usar coordenadas normalizadas positivas.")
    if x >= 1.0 or y >= 1.0 or x + width > 1.0 or y + height > 1.0:
        raise ValueError("The ROI must stay inside the normalized frame [0,1].")
    area = width * height
    if area < STATIC_DISCOVERY_MIN_ROI_AREA:
        raise ValueError(
            f"The ROI is too small ({area:.4f}); minimum {STATIC_DISCOVERY_MIN_ROI_AREA:.4f} of the frame."
        )
    if area > STATIC_DISCOVERY_MAX_ROI_AREA:
        raise ValueError(
            f"The ROI is too large ({area:.4f}); maximum {STATIC_DISCOVERY_MAX_ROI_AREA:.2f} of the frame."
        )
    return {
        "x": round(float(x), 6),
        "y": round(float(y), 6),
        "width": round(float(width), 6),
        "height": round(float(height), 6),
        "area": round(float(area), 6),
        "coordinateSpace": "normalized",
    }


def _lighten_static_check(check: dict[str, Any]) -> dict[str, Any]:
    light = {
        "index": check.get("index"),
        "label": check.get("label"),
        "timestamp": check.get("timestamp"),
        "offsetSeconds": check.get("offsetSeconds"),
        "present": bool(check.get("present")),
        "candidate": bool(check.get("candidate")),
        "candidateConfidence": check.get("candidateConfidence"),
        "candidateReason": check.get("candidateReason"),
        "score": check.get("score"),
        "previewFrameUrl": check.get("previewFrameUrl"),
        "bestFrameUrl": check.get("bestFrameUrl"),
        "roi": check.get("roi"),
        "changeScore": check.get("changeScore"),
        "similarityScore": check.get("similarityScore"),
        "bestRejectedScore": check.get("bestRejectedScore"),
        "bestRejectedBound": check.get("bestRejectedBound"),
        "effectiveThreshold": check.get("effectiveThreshold"),
        "baselineSimilarityScore": check.get("baselineSimilarityScore"),
        "similarityDelta": check.get("similarityDelta"),
        "darkObjectScore": check.get("darkObjectScore"),
        "baselineDarkObjectScore": check.get("baselineDarkObjectScore"),
        "darkObjectDelta": check.get("darkObjectDelta"),
        "darkAreaFraction": check.get("darkAreaFraction"),
        "largestDarkComponent": check.get("largestDarkComponent"),
        "darkStructurePenalty": check.get("darkStructurePenalty"),
        "largestDarkComponentWidth": check.get("largestDarkComponentWidth"),
        "largestDarkComponentHeight": check.get("largestDarkComponentHeight"),
        "largestDarkComponentAspect": check.get("largestDarkComponentAspect"),
        "darkComponentEdgeContact": check.get("darkComponentEdgeContact"),
        "darkComponentTouchesBorder": check.get("darkComponentTouchesBorder"),
        "darkAreaDelta": check.get("darkAreaDelta"),
        "darkComponentDelta": check.get("darkComponentDelta"),
        "darkPersistence": check.get("darkPersistence"),
        "persistentDarkFrames": check.get("persistentDarkFrames"),
        "roiObjectScore": check.get("roiObjectScore"),
        "combinedScore": check.get("combinedScore"),
        "decision": check.get("decision"),
        "reason": check.get("reason"),
        "probeWindow": check.get("probeWindow"),
    }
    clip = check.get("clip")
    if isinstance(clip, dict):
        light["clip"] = {
            "url": clip.get("url") or "",
            "start_dt": clip.get("start_dt"),
            "end_dt": clip.get("end_dt"),
            "duration_seconds": clip.get("duration_seconds"),
        }
    probe = check.get("probe")
    if isinstance(probe, dict):
        best_hit = probe.get("best_hit")
        best_hit_light: dict[str, Any] | None = None
        if isinstance(best_hit, dict):
            best_hit_light = {
                "timestamp_seconds": best_hit.get("timestamp_seconds"),
                "timestamp_label": best_hit.get("timestamp_label"),
                "score": best_hit.get("score"),
                "similarityScore": best_hit.get("similarityScore"),
                "changeScore": best_hit.get("changeScore"),
                "darkObjectScore": best_hit.get("darkObjectScore"),
                "darkAreaFraction": best_hit.get("darkAreaFraction"),
                "largestDarkComponent": best_hit.get("largestDarkComponent"),
                "darkStructurePenalty": best_hit.get("darkStructurePenalty"),
                "darkAreaDelta": best_hit.get("darkAreaDelta"),
                "darkComponentDelta": best_hit.get("darkComponentDelta"),
                "rawRoiObjectScore": best_hit.get("rawRoiObjectScore"),
                "roiObjectScore": best_hit.get("roiObjectScore"),
                "combinedScore": best_hit.get("combinedScore"),
                "bbox": best_hit.get("bbox"),
                "zone_id": best_hit.get("zone_id"),
                "crop_url": best_hit.get("crop_url") or "",
                "annotated_frame_url": best_hit.get("annotated_frame_url") or "",
            }
        light["probe"] = {
            "present": bool(probe.get("present")),
            "candidate": bool(probe.get("candidate")),
            "candidateConfidence": probe.get("candidateConfidence"),
            "candidateReason": probe.get("candidateReason"),
            "duration_seconds": probe.get("duration_seconds"),
            "frames_reviewed": probe.get("frames_reviewed"),
            "similarity_threshold": probe.get("similarity_threshold"),
            "effective_similarity_threshold": probe.get("effective_similarity_threshold"),
            "changeThreshold": probe.get("changeThreshold"),
            "combinedThreshold": probe.get("combinedThreshold"),
            "visualSupportThreshold": probe.get("visualSupportThreshold"),
            "changeScore": probe.get("changeScore"),
            "similarityScore": probe.get("similarityScore"),
            # Lo que antes se tiraba: que tan cerca estuvo el mejor candidato
            # rechazado. Sin esto un 0.000 no distingue "no se parece en nada"
            # de "fallo por cuatro centesimas".
            "bestRejectedScore": probe.get("bestRejectedScore"),
            "bestRejectedBound": probe.get("bestRejectedBound"),
            "effectiveThreshold": probe.get("effectiveThreshold"),
            "baselineSimilarityScore": probe.get("baselineSimilarityScore"),
            "similarityDelta": probe.get("similarityDelta"),
            "darkObjectScore": probe.get("darkObjectScore"),
            "baselineDarkObjectScore": probe.get("baselineDarkObjectScore"),
            "darkObjectDelta": probe.get("darkObjectDelta"),
            "darkAreaFraction": probe.get("darkAreaFraction"),
            "largestDarkComponent": probe.get("largestDarkComponent"),
            "darkStructurePenalty": probe.get("darkStructurePenalty"),
            "largestDarkComponentWidth": probe.get("largestDarkComponentWidth"),
            "largestDarkComponentHeight": probe.get("largestDarkComponentHeight"),
            "largestDarkComponentAspect": probe.get("largestDarkComponentAspect"),
            "darkComponentEdgeContact": probe.get("darkComponentEdgeContact"),
            "darkComponentTouchesBorder": probe.get("darkComponentTouchesBorder"),
            "darkAreaDelta": probe.get("darkAreaDelta"),
            "darkComponentDelta": probe.get("darkComponentDelta"),
            "darkPersistence": probe.get("darkPersistence"),
            "persistentDarkFrames": probe.get("persistentDarkFrames"),
            "roiObjectScore": probe.get("roiObjectScore"),
            "combinedScore": probe.get("combinedScore"),
            "decision": probe.get("decision"),
            "reason": probe.get("reason"),
            "roi": probe.get("roi"),
            "roi_reference_url": probe.get("roi_reference_url") or "",
            "roi_sample_url": probe.get("roi_sample_url") or "",
            "roi_annotated_frame_url": probe.get("roi_annotated_frame_url") or "",
            "best_hit": best_hit_light,
        }
    return light


def _lighten_static_candidate_window(window: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(window, dict):
        return None
    light = dict(window)
    for key in ("preAppearanceCheck", "postAppearanceCheck"):
        nested = light.get(key)
        if isinstance(nested, dict):
            light[key] = {
                "index": nested.get("index"),
                "label": nested.get("label"),
                "timestamp": nested.get("timestamp"),
                "offsetSeconds": nested.get("offsetSeconds"),
                "present": bool(nested.get("present")),
                "candidate": bool(nested.get("candidate")),
                "candidateConfidence": nested.get("candidateConfidence"),
                "candidateReason": nested.get("candidateReason"),
                "score": nested.get("score"),
                "changeScore": nested.get("changeScore"),
                "similarityScore": nested.get("similarityScore"),
                "darkStructurePenalty": nested.get("darkStructurePenalty"),
                "combinedScore": nested.get("combinedScore"),
                "decision": nested.get("decision"),
                "reason": nested.get("reason"),
            }
    return light



def _collect_person_reference_paths(
    result_payload: dict[str, Any],
    *,
    selected_person_index: int | None = None,
    max_references: int = 12,
) -> list[Path]:
    first_match = result_payload.get("first_match") or {}
    people = first_match.get("associated_people") or []

    candidates: list[dict[str, Any]] = []
    if isinstance(people, list):
        for person in people:
            if not isinstance(person, dict):
                continue
            crop_path = str(person.get("crop_path") or "").strip()
            if not crop_path:
                continue
            path = Path(crop_path)
            if not path.exists():
                continue
            candidates.append(person)

    def append_path(path: Path, *, confidence: float = 0.0, near: bool = False) -> None:
        if path.exists():
            candidates.append(
                {
                    "crop_path": str(path),
                    "confidence": confidence,
                    "is_near_object": near,
                    "distance_to_object": 0.0 if near else 999999.0,
                }
            )

    deep = result_payload.get("deep") or {}
    if isinstance(deep, dict):
        persons_dir = str(deep.get("persons_dir") or "").strip()
        if persons_dir:
            for path in sorted(Path(persons_dir).glob("*.jpg")):
                append_path(path, confidence=0.0, near=("near" in path.name or "scene" in path.name))

        matches = deep.get("matches") or []
        if isinstance(matches, list):
            for match in matches:
                if not isinstance(match, dict):
                    continue
                for person in match.get("associated_people") or []:
                    if not isinstance(person, dict):
                        continue
                    crop_path = str(person.get("crop_path") or "").strip()
                    if crop_path:
                        append_path(
                            Path(crop_path),
                            confidence=float(person.get("confidence", 0.0) or 0.0),
                            near=bool(person.get("is_near_object")),
                        )

    def sort_key(person: dict[str, Any]) -> tuple[int, float, float]:
        return (
            0 if person.get("is_near_object") else 1,
            float(person.get("distance_to_object", 999999.0) or 999999.0),
            -float(person.get("confidence", 0.0) or 0.0),
        )

    ordered = sorted(candidates, key=sort_key)
    if selected_person_index is not None and 0 <= int(selected_person_index) < len(candidates):
        picked = candidates[int(selected_person_index)]
        ordered = [picked] + [person for person in ordered if person is not picked]

    unique: list[Path] = []
    seen: set[str] = set()
    for person in ordered:
        path = Path(str(person.get("crop_path"))).resolve()
        key = str(path)
        if key in seen:
            continue
        seen.add(key)
        unique.append(path)
        if len(unique) >= max_references:
            break
    return unique


def _collect_reference_paths_from_urls(
    *,
    job: JobState,
    urls: list[str] | None,
    max_references: int = 12,
) -> list[Path]:
    if not isinstance(urls, list):
        return []
    unique: list[Path] = []
    seen: set[str] = set()
    for raw in urls:
        path = _resolve_job_artifact_path(job, raw)
        if path is None or not path.exists():
            continue
        key = str(path.resolve())
        if key in seen:
            continue
        seen.add(key)
        unique.append(path)
        if len(unique) >= max_references:
            break
    return unique



def _person_context_window_seconds(radius: float) -> tuple[float, float]:
    safe_radius = max(10.0, float(radius or 25.0))
    before_seconds = min(75.0, max(30.0, safe_radius * 1.5))
    after_seconds = min(75.0, max(30.0, safe_radius * 1.5))
    return before_seconds, after_seconds


app = FastAPI(title="Innova AI Investigation Runtime API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

register_event_monitor(app)
app.include_router(health_router)
app.include_router(bridge_router)
app.include_router(job_router)
app.include_router(artifact_router)
app.include_router(person_tracking_router)


@app.on_event("startup")
def restore_persisted_runtime_jobs() -> None:
    """Recupera el catalogo de jobs y aplica retencion solo a trabajos nuevos."""
    output_root = runtime_config.OUTPUT_DIR / "api_jobs"
    cleanup = _cleanup_expired_jobs(
        output_root,
        retention_days=runtime_config.JOB_RETENTION_DAYS,
    )
    restored = _restore_jobs(output_root)
    LOGGER.info("Runtime job recovery: cleanup=%s restored=%s", cleanup, restored)

    global _retention_thread
    if runtime_config.JOB_RETENTION_DAYS <= 0:
        return
    if _retention_thread is not None and _retention_thread.is_alive():
        return

    _RETENTION_STOP.clear()

    def retention_loop() -> None:
        while not _RETENTION_STOP.wait(RETENTION_SWEEP_INTERVAL_SECONDS):
            stats = _cleanup_expired_jobs(
                output_root,
                retention_days=runtime_config.JOB_RETENTION_DAYS,
            )
            LOGGER.info("Runtime job retention sweep: %s", stats)

    _retention_thread = threading.Thread(
        target=retention_loop,
        name="runtime-job-retention",
        daemon=True,
    )
    _retention_thread.start()


@app.on_event("shutdown")
def stop_job_retention_sweep() -> None:
    _RETENTION_STOP.set()


@app.post("/api/investigation/roi-interaction-search")
async def start_roi_interaction_search(
    request: Request,
    background: BackgroundTasks,
    propertyId: str = Form(""),
    propertyName: str = Form(""),
    vendor: str = Form(...),
    host: str = Form(""),
    httpPort: int = Form(0),
    sdkPort: int = Form(0),
    nvrName: str = Form(""),
    nvrId: str = Form(""),
    username: str = Form(""),
    password: str | None = Form(None),
    cameraId: str = Form(""),
    cameraName: str = Form(""),
    logicalChannel: int = Form(...),
    startDt: str = Form(...),
    endDt: str = Form(...),
    caseName: str = Form("roi-interaction-search"),
    roi: str = Form(...),
    interactionType: str = Form("possible_vehicle_impact"),
    chunkMinutes: float = Form(10.0),
    sampleEverySeconds: float = Form(1.5),
    prePostSeconds: float = Form(20.0),
) -> dict[str, Any]:
    resolved_vendor = str(vendor or "").strip()
    resolved_host = str(host or "").strip()
    resolved_http_port = int(httpPort or 0)
    resolved_sdk_port = int(sdkPort or 0)
    resolved_nvr_name = str(nvrName or "").strip()

    backend_profile = _load_backend_nvr_profile(nvrId)
    if not backend_profile:
        backend_profile = _load_backend_nvr_profile_by_hint(
            nvr_name=nvrName,
            property_id=propertyId,
            property_name=propertyName,
            host=host,
        )
    if backend_profile:
        resolved_vendor = str(backend_profile.get("brand") or backend_profile.get("vendor") or resolved_vendor or "").strip()
        resolved_host = str(backend_profile.get("host") or resolved_host or "").strip()
        resolved_http_port = int(backend_profile.get("httpPort") or resolved_http_port or 0)
        resolved_sdk_port = int(backend_profile.get("sdkPort") or resolved_sdk_port or 0)
        resolved_nvr_name = str(backend_profile.get("name") or resolved_nvr_name or "").strip()

    normalized_vendor = _normalize_vendor(resolved_vendor)
    if normalized_vendor not in ("hikvision", "dahua"):
        raise HTTPException(status_code=400, detail=f"Vendor no soportado para ROI interaction search: {resolved_vendor or vendor}")

    resolved_user, resolved_pass = _resolve_nvr_credentials(
        nvr_id=nvrId,
        nvr_name=resolved_nvr_name,
        vendor=normalized_vendor,
        host=resolved_host,
        http_port=resolved_http_port,
        sdk_port=resolved_sdk_port,
        username=username,
        password=password,
    )
    if not resolved_host or not resolved_sdk_port:
        raise HTTPException(
            status_code=400,
            detail=(
                "Falta host o sdkPort del NVR. "
                f"Recibido nvrId={nvrId or '-'}, nvrName={nvrName or '-'}, "
                f"propertyId={propertyId or '-'}, host={resolved_host or '-'}, "
                f"sdkPort={resolved_sdk_port or 0}, backendProfile={'yes' if backend_profile else 'no'}."
            ),
        )
    if not resolved_user or not resolved_pass:
        raise HTTPException(
            status_code=400,
            detail=(
                "Faltan credenciales del NVR para ROI interaction search. "
                f"Recibido nvrId={nvrId or '-'}, nvrName={resolved_nvr_name or nvrName or '-'}, "
                f"propertyId={propertyId or '-'}, username={'yes' if resolved_user else 'no'}, "
                f"password={'yes' if resolved_pass else 'no'}, backendProfile={'yes' if backend_profile else 'no'}."
            ),
        )

    try:
        start_dt = _parse_iso_dt(startDt)
        end_dt = _parse_iso_dt(endDt)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid dates: {exc}") from exc
    if end_dt <= start_dt:
        raise HTTPException(status_code=400, detail="endDt must be later than startDt.")
    if start_dt > _latest_searchable_moment() or end_dt > _latest_searchable_moment():
        raise HTTPException(status_code=400, detail="Pick a date and time in the past.")

    try:
        normalized_roi = _parse_static_discovery_roi(roi)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    chunk_minutes = _clamp_float(chunkMinutes, default=10.0, min_value=2.0, max_value=30.0)
    sample_seconds = _clamp_float(sampleEverySeconds, default=1.5, min_value=0.5, max_value=8.0)
    context_seconds = _clamp_float(prePostSeconds, default=20.0, min_value=5.0, max_value=60.0)

    job_id = uuid.uuid4().hex
    job_dir = OUTPUT_ROOT / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    job = JobState(
        job_id=job_id,
        created_at=_now_iso(),
        updated_at=_now_iso(),
        status="running",
        stage="prepare",
        detail="Job creado. Preparando ROI interaction search...",
        progress=0.02,
        base_url=_resolve_public_api_base(request),
        job_dir=job_dir,
    )
    with JOBS_LOCK:
        JOBS[job_id] = job
        _persist_job_state(job)

    def runner() -> None:
        events: list[dict[str, Any]] = []
        chunks_processed = 0
        chunks_failed = 0
        limitations: list[str] = [
            "AI candidates require human review; this workflow does not make a legal fault determination.",
            "Low light, occlusion, glare, or low camera angle can hide physical contact.",
        ]
        try:
            with ENGINE_LOCK:
                downloads_dir = job_dir / "roi_interaction" / "downloads"
                analysis_dir = job_dir / "roi_interaction" / "analysis"
                downloads_dir.mkdir(parents=True, exist_ok=True)
                analysis_dir.mkdir(parents=True, exist_ok=True)
                bridge = _build_investigation_bridge(normalized_vendor, downloads_dir)
                total_seconds = max(1.0, (end_dt - start_dt).total_seconds())
                cursor = start_dt
                chunk_index = 0
                consecutive_failures = 0
                chunk_delta = timedelta(minutes=chunk_minutes)

                while cursor < end_dt:
                    if _job_cancel_requested(job_id):
                        break
                    chunk_index += 1
                    chunk_start = cursor
                    chunk_end = min(end_dt, cursor + chunk_delta)
                    ratio_start = max(0.0, (chunk_start - start_dt).total_seconds() / total_seconds)
                    ratio_end = max(0.0, (chunk_end - start_dt).total_seconds() / total_seconds)
                    _update_job(
                        job_id,
                        stage="download",
                        detail=f"Chunk {chunk_index}: downloading {_dt_to_payload(chunk_start)} to {_dt_to_payload(chunk_end)}. Events: {len(events)}",
                        progress=0.04 + (0.88 * ratio_start),
                    )
                    chunk_dir = downloads_dir / f"chunk_{chunk_index:04d}"
                    chunk_dir.mkdir(parents=True, exist_ok=True)
                    try:
                        clip_result = _download_investigation_clip(
                            vendor=normalized_vendor,
                            bridge=bridge,
                            host=resolved_host,
                            sdk_port=resolved_sdk_port,
                            username=resolved_user,
                            password=resolved_pass,
                            logical_channel=int(logicalChannel),
                            start_dt=chunk_start,
                            end_dt=chunk_end,
                            local_target_dir=chunk_dir,
                            progress_callback=lambda s, d: _update_job(job_id, stage=s, detail=d),
                        )
                        clip_path = ensure_openable_clip(Path(clip_result["final_local_path"]), output_dir=chunk_dir)
                        scan = _scan_clip_for_roi_interactions(
                            video_path=clip_path,
                            output_dir=analysis_dir / f"chunk_{chunk_index:04d}",
                            roi=normalized_roi,
                            chunk_start_dt=chunk_start,
                            range_start_dt=start_dt,
                            sample_every_seconds=sample_seconds,
                            pre_post_seconds=context_seconds,
                            max_events=6,
                            should_cancel=lambda: _job_cancel_requested(job_id),
                            on_progress=lambda ratio: _update_job(
                                job_id,
                                stage="analysis",
                                detail=f"Chunk {chunk_index}: analyzing ROI {int(max(0.0, min(1.0, ratio)) * 100)}%. Events: {len(events)}",
                                progress=0.04 + (0.88 * (ratio_start + ((ratio_end - ratio_start) * max(0.0, min(1.0, ratio))))),
                            ),
                        )
                        chunks_processed += 1
                        consecutive_failures = 0
                        chunk_events = scan.get("events") if isinstance(scan, dict) else []
                        if isinstance(chunk_events, list):
                            for event in chunk_events:
                                if not isinstance(event, dict):
                                    continue
                                event2 = dict(event)
                                event2["eventId"] = f"roi-event-{len(events) + 1:03d}"
                                event2["chunkIndex"] = chunk_index
                                event2["chunkStartDt"] = _dt_to_payload(chunk_start)
                                event2["chunkEndDt"] = _dt_to_payload(chunk_end)
                                events.append(event2)
                            events.sort(key=lambda item: (-float(item.get("confidence", 0.0) or 0.0), str(item.get("timestamp") or "")))
                        if not chunk_events:
                            for child in chunk_dir.glob("*"):
                                try:
                                    if child.is_file():
                                        child.unlink()
                                except Exception:
                                    pass

                        partial_events: list[dict[str, Any]] = []
                        for event in events[:20]:
                            event_light = dict(event)
                            event_light["frameUrl"] = _artifact_url_for_path(job, event_light.get("frame_path"))
                            event_light["clipUrl"] = _artifact_url_for_openable_video_path(job, event_light.get("clip_path"))
                            partial_events.append(event_light)
                        _update_job_partial(
                            job_id,
                            {
                                "mode": "roi_interaction_search",
                                "events": partial_events,
                                "summary": {
                                    "chunksProcessed": chunks_processed,
                                    "chunksFailed": chunks_failed,
                                    "eventsFound": len(events),
                                    "currentChunk": chunk_index,
                                },
                            },
                        )
                    except Exception as chunk_exc:
                        chunks_failed += 1
                        consecutive_failures += 1
                        failure_detail = (
                            f"Chunk {chunk_index} failed "
                            f"({_dt_to_payload(chunk_start)} a {_dt_to_payload(chunk_end)}): {chunk_exc}"
                        )
                        limitations.append(failure_detail)
                        _update_job(
                            job_id,
                            stage="download_warning",
                            detail=failure_detail,
                            progress=0.04 + (0.88 * ratio_end),
                        )
                        _update_job_partial(
                            job_id,
                            {
                                "mode": "roi_interaction_search",
                                "events": [],
                                "summary": {
                                    "chunksProcessed": chunks_processed,
                                    "chunksFailed": chunks_failed,
                                    "consecutiveFailures": consecutive_failures,
                                    "eventsFound": len(events),
                                    "currentChunk": chunk_index,
                                    "lastError": failure_detail,
                                },
                            },
                        )
                    cursor = chunk_end

                final_events: list[dict[str, Any]] = []
                for event in events[:30]:
                    event_final = dict(event)
                    event_final["frameUrl"] = _artifact_url_for_path(job, event_final.get("frame_path"))
                    event_final["clipUrl"] = _artifact_url_for_openable_video_path(job, event_final.get("clip_path"))
                    final_events.append(event_final)

                result_payload = {
                    "job_id": job_id,
                    "mode": "roi_interaction_search",
                    "case_name": caseName,
                    "interactionType": interactionType,
                    "investigation_context": {
                        "vendor": normalized_vendor,
                        "host": resolved_host,
                        "httpPort": resolved_http_port,
                        "sdkPort": resolved_sdk_port,
                        "nvrName": resolved_nvr_name,
                        "nvrId": str(nvrId or "").strip(),
                        "cameraId": str(cameraId or "").strip(),
                        "cameraName": str(cameraName or "").strip(),
                        "logicalChannel": int(logicalChannel),
                        "username": resolved_user,
                    },
                    "events": final_events,
                    "summary": {
                        "rangeStartDt": _dt_to_payload(start_dt),
                        "rangeEndDt": _dt_to_payload(end_dt),
                        "durationSeconds": round(total_seconds, 2),
                        "chunksProcessed": chunks_processed,
                        "chunksFailed": chunks_failed,
                        "eventsFound": len(events),
                        "eventsReturned": len(final_events),
                        "roi": normalized_roi,
                        "settings": {
                            "chunkMinutes": chunk_minutes,
                            "sampleEverySeconds": sample_seconds,
                            "prePostSeconds": context_seconds,
                        },
                        "limitations": limitations,
                    },
                }
                with JOBS_LOCK:
                    job2 = JOBS.get(job_id)
                    if not job2:
                        return
                    if job2.cancel_requested:
                        job2.status = "cancelled"
                        job2.stage = "cancelled"
                        job2.detail = "ROI interaction search cancelled by the user."
                    else:
                        job2.status = "done"
                        job2.stage = "done"
                        job2.detail = "ROI interaction search completado."
                    job2.progress = 1.0 if not job2.cancel_requested else min(0.99, float(job2.progress or 0.0))
                    job2.result = result_payload
                    job2.partial_result = None
                    job2.updated_at = _now_iso()
                    _persist_job_state(job2)
        except Exception as exc:
            with JOBS_LOCK:
                job2 = JOBS.get(job_id)
                if job2:
                    job2.status = "error"
                    job2.stage = "error"
                    job2.detail = "ROI interaction search failed."
                    job2.error = str(exc)
                    job2.updated_at = _now_iso()
                    _persist_job_state(job2)

    background.add_task(runner)
    return {"ok": True, "jobId": job_id, "status": "running"}


@app.post("/api/investigation/static-object-discovery")
async def start_static_object_discovery(
    request: Request,
    background: BackgroundTasks,
    vendor: str = Form(...),
    host: str = Form(...),
    httpPort: int = Form(0),
    sdkPort: int = Form(...),
    nvrName: str = Form(""),
    nvrId: str = Form(""),
    username: str = Form(""),
    password: str | None = Form(None),
    cameraId: str = Form(""),
    cameraName: str = Form(""),
    logicalChannel: int = Form(...),
    startDt: str = Form(...),
    endDt: str = Form(...),
    caseName: str = Form("static-object-discovery"),
    similarityThreshold: float = Form(0.58),
    microclipSeconds: float = Form(8.0),
    targetWindowSeconds: float = Form(30.0),
    maxIterations: int = Form(12),
    representativeFrames: int = Form(5),
    roi: str = Form(""),
    queryImage: UploadFile = File(...),
) -> dict[str, Any]:
    resolved_vendor = str(vendor or "").strip()
    resolved_host = str(host or "").strip()
    resolved_http_port = int(httpPort or 0)
    resolved_sdk_port = int(sdkPort or 0)
    resolved_nvr_name = str(nvrName or "").strip()

    backend_profile = _load_backend_nvr_profile(nvrId)
    if backend_profile:
        resolved_vendor = str(backend_profile.get("brand") or resolved_vendor or "").strip()
        resolved_host = str(backend_profile.get("host") or resolved_host or "").strip()
        resolved_http_port = int(backend_profile.get("httpPort") or resolved_http_port or 0)
        resolved_sdk_port = int(backend_profile.get("sdkPort") or resolved_sdk_port or 0)
        resolved_nvr_name = str(backend_profile.get("name") or resolved_nvr_name or "").strip()

    normalized_vendor = _normalize_vendor(resolved_vendor)
    if normalized_vendor not in ("hikvision", "dahua"):
        raise HTTPException(status_code=400, detail=f"Vendor no soportado: {resolved_vendor or vendor}")

    resolved_user, resolved_pass = _resolve_nvr_credentials(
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
        raise HTTPException(status_code=400, detail="Missing NVR credentials for static discovery.")

    try:
        start_dt = _parse_iso_dt(startDt)
        end_dt = _parse_iso_dt(endDt)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid dates: {exc}") from exc
    if end_dt <= start_dt:
        raise HTTPException(status_code=400, detail="endDt must be later than startDt.")
    now_local = _latest_searchable_moment()
    if start_dt > now_local or end_dt > now_local:
        raise HTTPException(
            status_code=400,
            detail="Pick a date and time in the past. We cannot search future recordings.",
        )
    requested_microclip_seconds = float(microclipSeconds or STATIC_DISCOVERY_DEFAULT_MICROCLIP_SECONDS)
    if requested_microclip_seconds > STATIC_DISCOVERY_MAX_MICROCLIP_SECONDS:
        raise HTTPException(
            status_code=400,
            detail=(
                "microclipSeconds excede el máximo permitido. "
                f"Máximo: {STATIC_DISCOVERY_MAX_MICROCLIP_SECONDS:.0f}s."
            ),
        )
    clip_seconds = _clamp_float(
        microclipSeconds,
        default=STATIC_DISCOVERY_DEFAULT_MICROCLIP_SECONDS,
        min_value=2.0,
        max_value=STATIC_DISCOVERY_MAX_MICROCLIP_SECONDS,
    )
    target_seconds = max(STATIC_DISCOVERY_MIN_TARGET_WINDOW_SECONDS, float(targetWindowSeconds or 30.0))
    iterations_limit = max(1, min(int(maxIterations or 12), STATIC_DISCOVERY_MAX_ITERATIONS))
    representative_frame_count = max(1, min(int(representativeFrames or 5), 12))
    try:
        normalized_roi = _parse_static_discovery_roi(roi)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if normalized_roi and representative_frame_count < 7:
        representative_frame_count = 7

    job_id = uuid.uuid4().hex
    job_dir = OUTPUT_ROOT / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    inputs_dir = job_dir / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    query_path = inputs_dir / "query.jpg"
    content = await queryImage.read()
    if not content:
        raise HTTPException(status_code=400, detail="queryImage is empty.")
    query_path.write_bytes(content)

    base_url = _resolve_public_api_base(request)
    job = JobState(
        job_id=job_id,
        created_at=_now_iso(),
        updated_at=_now_iso(),
        status="running",
        stage="prepare",
        # El canal y la camara que el RUNTIME recibio, no los que la pantalla
        # cree haber mandado. Si no coinciden, el investigador lo ve en la
        # consola en vez de descubrirlo tres jobs despues.
        detail=(
            f"Job created. Searching channel {int(logicalChannel)}"
            + (f" ({str(cameraName).strip()})" if str(cameraName or '').strip() else "")
            + "..."
        ),
        progress=0.02,
        base_url=base_url,
        job_dir=job_dir,
    )
    with JOBS_LOCK:
        JOBS[job_id] = job
        _persist_job_state(job)

    def runner() -> None:
        runner_started = time.perf_counter()
        try:
            with ENGINE_LOCK:
                discovery_dir = job_dir / "static_discovery"
                downloads_dir = discovery_dir / "downloads"
                probes_dir = discovery_dir / "probes"
                downloads_dir.mkdir(parents=True, exist_ok=True)
                probes_dir.mkdir(parents=True, exist_ok=True)

                total_range_seconds = max(1.0, (end_dt - start_dt).total_seconds())
                half_clip = timedelta(seconds=clip_seconds / 2.0)
                checks: list[dict[str, Any]] = []
                check_index = 0
                bridge = _build_investigation_bridge(normalized_vendor, downloads_dir)
                baseline_roi_path: Path | None = None
                baseline_similarity_score: float | None = None

                def on_progress(stage: str, detail: str, ratio: float) -> None:
                    progress = 0.04 + (0.94 * max(0.0, min(1.0, float(ratio))))
                    _update_job(job_id, stage=stage, detail=detail, progress=progress)

                def clamp_probe_window(center_dt: datetime) -> tuple[datetime, datetime]:
                    desired = timedelta(seconds=clip_seconds)
                    probe_start = center_dt - half_clip
                    probe_end = center_dt + half_clip
                    if probe_start < start_dt:
                        probe_start = start_dt
                        probe_end = min(end_dt, probe_start + desired)
                    if probe_end > end_dt:
                        probe_end = end_dt
                        probe_start = max(start_dt, probe_end - desired)
                    if probe_end <= probe_start:
                        probe_start = max(start_dt, min(center_dt, end_dt) - desired)
                        probe_end = min(end_dt, probe_start + desired)
                    return probe_start, probe_end

                # Reintentos de descarga.
                #
                # Una sola descarga fallida mataba el barrido completo: 16 horas
                # de busqueda perdidas porque el NVR no entrego un microclip de
                # 8 s. Hay dos causas distintas y cada una tiene su remedio:
                #
                #   - Fallo transitorio del SDK o del tunel SSH -> reintentar
                #     el mismo instante suele bastar.
                #   - No hay grabacion en ese instante (hueco del NVR) -> el
                #     mismo instante nunca va a funcionar; hay que correrse unos
                #     segundos hacia adentro del rango.
                #
                # El presupuesto global evita que un NVR caido convierta un
                # barrido de 13 sondas en 40 descargas fallidas.
                retry_budget = STATIC_PROBE_RETRY_BUDGET

                def download_probe_with_retries(
                    probe_start: datetime,
                    probe_end: datetime,
                    target_dir: Path,
                    label: str,
                ) -> dict[str, Any]:
                    nonlocal retry_budget
                    attempts: list[dict[str, Any]] = []
                    span = probe_end - probe_start
                    range_middle = start_dt + (end_dt - start_dt) / 2
                    # Hacia adentro del rango: si la sonda esta al final, se
                    # corre hacia atras; si esta al principio, hacia adelante.
                    nudge = timedelta(seconds=STATIC_PROBE_RETRY_NUDGE_SECONDS)
                    if probe_start >= range_middle:
                        nudge = -nudge

                    plans: list[tuple[datetime, datetime, str]] = [
                        (probe_start, probe_end, "same_moment"),
                        (probe_start, probe_end, "same_moment_retry"),
                    ]
                    nudged_start = probe_start + nudge
                    nudged_end = nudged_start + span
                    if start_dt <= nudged_start and nudged_end <= end_dt:
                        plans.append((nudged_start, nudged_end, "nudged"))

                    for index, (attempt_start, attempt_end, kind) in enumerate(plans):
                        if index > 0:
                            if retry_budget <= 0:
                                break
                            retry_budget -= 1
                            _update_job(
                                job_id,
                                stage="static_probe",
                                detail=(
                                    f"Retrying the {_dt_to_payload(attempt_start)} microclip "
                                    f"(attempt {index + 1} of {len(plans)})."
                                ),
                            )
                        if _job_cancel_requested(job_id):
                            raise _JobCancelled()
                        attempt_started = time.perf_counter()
                        try:
                            return _download_investigation_clip(
                                vendor=normalized_vendor,
                                bridge=bridge,
                                host=resolved_host,
                                sdk_port=resolved_sdk_port,
                                username=resolved_user,
                                password=resolved_pass,
                                logical_channel=int(logicalChannel),
                                start_dt=attempt_start,
                                end_dt=attempt_end,
                                local_target_dir=target_dir,
                                nvr_id=str(nvrId or "").strip(),
                                nvr_name=resolved_nvr_name,
                                camera_id=str(cameraId or "").strip(),
                                camera_name=str(cameraName or "").strip(),
                                progress_callback=lambda s, d: _update_job(job_id, stage=s, detail=d),
                            )
                        except _JobCancelled:
                            raise
                        except Exception as exc:
                            attempts.append(
                                {
                                    "kind": kind,
                                    "startDt": _dt_to_payload(attempt_start),
                                    "endDt": _dt_to_payload(attempt_end),
                                    "seconds": round(time.perf_counter() - attempt_started, 2),
                                    "error": str(exc),
                                }
                            )
                    raise _ProbeDownloadError(
                        label=label,
                        channel=int(logicalChannel),
                        attempts=attempts,
                    )

                # Progreso en vivo del barrido.
                #
                # Hasta ahora los checks solo salian al final, dentro de result,
                # asi que durante todo el analisis la pantalla no tenia nada que
                # mostrar salvo un porcentaje. El frontend ya sabe leer
                # partialResult mientras el job corre; solo faltaba publicarlo.
                #
                # Se manda la version ligera: sin el probe crudo, que trae
                # metricas de ROI y rutas que la UI no usa y pesan en cada poll.
                bracket_state: dict[str, Any] = {}

                def publish_progress() -> None:
                    try:
                        light = [_lighten_static_check(item) for item in checks]
                        payload: dict[str, Any] = {
                            "mode": "static_object_discovery",
                            "job_id": job_id,
                            "checks": light,
                            "static_discovery": {
                                "status": "running",
                                "checks": light,
                                "range": {
                                    "startDt": _dt_to_payload(start_dt),
                                    "endDt": _dt_to_payload(end_dt),
                                    "durationSeconds": round(total_range_seconds, 2),
                                },
                                "settings": {
                                    "similarityThreshold": float(similarityThreshold or 0.58),
                                    "microclipSeconds": clip_seconds,
                                    "targetWindowSeconds": target_seconds,
                                    "maxIterations": iterations_limit,
                                    "roi": normalized_roi,
                                },
                                "bracket": bracket_state or None,
                            },
                        }
                        _update_job_partial(job_id, payload)
                    except Exception:
                        # El progreso es informativo: si falla, el barrido sigue.
                        pass

                def run_check(center_dt: datetime, label: str, ratio: float) -> dict[str, Any]:
                    nonlocal check_index, baseline_roi_path, baseline_similarity_score
                    if _job_cancel_requested(job_id):
                        raise _JobCancelled()
                    check_index += 1
                    safe_label = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in label.lower())
                    check_dir = probes_dir / f"{check_index:02d}_{safe_label}"
                    check_downloads_dir = check_dir / "downloads"
                    check_dir.mkdir(parents=True, exist_ok=True)
                    check_downloads_dir.mkdir(parents=True, exist_ok=True)
                    probe_start, probe_end = clamp_probe_window(center_dt)
                    probe_seconds = (probe_end - probe_start).total_seconds()
                    if probe_seconds > STATIC_DISCOVERY_MAX_MICROCLIP_SECONDS + 0.001:
                        raise RuntimeError(
                            f"Static discovery tried to download a microclip that is too long ({probe_seconds:.1f}s)."
                        )
                    on_progress(
                        "static_probe",
                        f"Check {check_index}: {label} en {_dt_to_payload(center_dt)}",
                        ratio,
                    )
                    with _measure_job_phase(
                        job_id,
                        "static_probe_download",
                        label=label,
                        channel=int(logicalChannel),
                        requestedSeconds=round(probe_seconds, 2),
                    ):
                        clip_result = download_probe_with_retries(
                            probe_start,
                            probe_end,
                            check_downloads_dir,
                            label,
                        )
                    clip_path = ensure_openable_clip(
                        Path(clip_result["final_local_path"]),
                        output_dir=check_downloads_dir,
                    )
                    with _measure_job_phase(
                        job_id,
                        "static_probe_analysis",
                        label=label,
                        representativeFrames=representative_frame_count,
                        hasRoi=bool(normalized_roi),
                    ):
                        probe = probe_static_object_clip(
                            query_path=query_path,
                            video_path=clip_path,
                            output_dir=check_dir,
                            similarity_threshold=float(similarityThreshold or 0.58),
                            stage_label="static_probe",
                            sample_count=representative_frame_count,
                            roi=normalized_roi,
                            baseline_roi_path=baseline_roi_path,
                            baseline_similarity_score=baseline_similarity_score,
                            change_threshold=0.14,
                            combined_threshold=0.52,
                            require_change=bool(normalized_roi and baseline_roi_path is not None),
                        )
                    if normalized_roi and baseline_roi_path is None:
                        roi_reference = str(probe.get("roi_reference_path") or "").strip()
                        if roi_reference:
                            candidate_baseline = Path(roi_reference)
                            if candidate_baseline.exists():
                                baseline_roi_path = candidate_baseline
                        baseline_similarity_score = float(probe.get("similarityScore", 0.0) or 0.0)
                    best_hit = probe.get("best_hit") or {}
                    check = {
                        "index": check_index,
                        "label": label,
                        "timestamp": _dt_to_payload(center_dt),
                        "offsetSeconds": _offset_seconds(start_dt, center_dt),
                        "present": bool(probe.get("present")),
                        "candidate": bool(probe.get("candidate")),
                        "candidateConfidence": probe.get("candidateConfidence"),
                        "candidateReason": probe.get("candidateReason"),
                        "score": float(best_hit.get("score", 0.0) or 0.0) if isinstance(best_hit, dict) else 0.0,
                        "roi": normalized_roi,
                        "changeScore": float(probe.get("changeScore", 0.0) or 0.0),
                        "similarityScore": float(probe.get("similarityScore", 0.0) or 0.0),
                        "baselineSimilarityScore": probe.get("baselineSimilarityScore"),
                        "similarityDelta": float(probe.get("similarityDelta", 0.0) or 0.0),
                        "darkObjectScore": float(probe.get("darkObjectScore", 0.0) or 0.0),
                        "baselineDarkObjectScore": probe.get("baselineDarkObjectScore"),
                        "darkObjectDelta": float(probe.get("darkObjectDelta", 0.0) or 0.0),
                        "darkAreaFraction": float(probe.get("darkAreaFraction", 0.0) or 0.0),
                        "largestDarkComponent": float(probe.get("largestDarkComponent", 0.0) or 0.0),
                        "darkStructurePenalty": float(probe.get("darkStructurePenalty", 0.0) or 0.0),
                        "largestDarkComponentWidth": float(probe.get("largestDarkComponentWidth", 0.0) or 0.0),
                        "largestDarkComponentHeight": float(probe.get("largestDarkComponentHeight", 0.0) or 0.0),
                        "largestDarkComponentAspect": float(probe.get("largestDarkComponentAspect", 0.0) or 0.0),
                        "darkComponentEdgeContact": float(probe.get("darkComponentEdgeContact", 0.0) or 0.0),
                        "darkComponentTouchesBorder": float(probe.get("darkComponentTouchesBorder", 0.0) or 0.0),
                        "darkAreaDelta": float(probe.get("darkAreaDelta", 0.0) or 0.0),
                        "darkComponentDelta": float(probe.get("darkComponentDelta", 0.0) or 0.0),
                        "darkPersistence": float(probe.get("darkPersistence", 0.0) or 0.0),
                        "persistentDarkFrames": int(probe.get("persistentDarkFrames", 0) or 0),
                        "persistentVisualFrames": int(probe.get("persistentVisualFrames", 0) or 0),
                        "persistentVisualRatio": float(probe.get("persistentVisualRatio", 0.0) or 0.0),
                        "roiObjectScore": float(probe.get("roiObjectScore", 0.0) or 0.0),
                        "combinedScore": float(probe.get("combinedScore", 0.0) or 0.0),
                        "decision": probe.get("decision"),
                        "reason": probe.get("reason"),
                        "probeWindow": {
                            "startDt": _dt_to_payload(probe_start),
                            "endDt": _dt_to_payload(probe_end),
                            "startOffsetSeconds": _offset_seconds(start_dt, probe_start),
                            "endOffsetSeconds": _offset_seconds(start_dt, probe_end),
                        },
                        "clip": {
                            "path": str(clip_path),
                            "start_dt": _dt_to_payload(probe_start),
                            "end_dt": _dt_to_payload(probe_end),
                            "duration_seconds": round((probe_end - probe_start).total_seconds(), 2),
                        },
                        "previewFrameUrl": _artifact_url_for_path(
                            job, str(probe.get("preview_frame_path") or "")
                        ),
                        "bestFrameUrl": _artifact_url_for_path(
                            job,
                            str((best_hit or {}).get("annotated_frame_path") or "")
                            if isinstance(best_hit, dict)
                            else "",
                        ),
                        "probe": probe,
                    }
                    checks.append(check)
                    publish_progress()
                    return check

                def candidate_supports_presence(check: dict[str, Any]) -> bool:
                    if bool(check.get("present")):
                        return True
                    if str(check.get("candidateConfidence") or "").strip().lower() != "candidate":
                        return False
                    probe = check.get("probe") or {}
                    persistent_visual_frames = int(
                        probe.get("persistentVisualFrames", check.get("persistentVisualFrames", 0)) or 0
                    )
                    similarity_score = float(
                        probe.get("similarityScore", check.get("similarityScore", 0.0)) or 0.0
                    )
                    change_score = float(probe.get("changeScore", check.get("changeScore", 0.0)) or 0.0)
                    similarity_delta = float(
                        probe.get("similarityDelta", check.get("similarityDelta", 0.0)) or 0.0
                    )
                    roi_object_score = float(
                        probe.get("roiObjectScore", check.get("roiObjectScore", 0.0)) or 0.0
                    )
                    return (
                        persistent_visual_frames >= 2
                        and similarity_score >= max(0.30, float(similarityThreshold or 0.58) - 0.14)
                        and (
                            change_score >= 0.08
                            or similarity_delta >= 0.06
                            or roi_object_score >= 0.18
                        )
                    )

                def refine_candidate_anchor(seed_check: dict[str, Any], label: str, ratio: float) -> dict[str, Any] | None:
                    probe_window = seed_check.get("probeWindow") or {}
                    best_hit = (seed_check.get("probe") or {}).get("best_hit") or {}
                    best_offset = float(best_hit.get("timestamp_seconds", 0.0) or 0.0)
                    start_raw = str(probe_window.get("startDt") or "").strip()
                    if not start_raw:
                        return None
                    try:
                        anchor_start = _parse_iso_dt(start_raw)
                    except Exception:
                        return None
                    anchor_dt = anchor_start + timedelta(seconds=max(0.0, best_offset))
                    return run_check(anchor_dt, label, ratio)

                def check_timestamp_dt(check: dict[str, Any]) -> datetime | None:
                    raw = str(check.get("timestamp") or "").strip()
                    if not raw:
                        return None
                    try:
                        return _parse_iso_dt(raw)
                    except Exception:
                        return None

                start_check = run_check(start_dt, "range_start", 0.08)
                end_check = run_check(end_dt, "range_end", 0.18)
                object_present_at_start = bool(start_check.get("present"))
                object_present_at_end = bool(end_check.get("present"))
                lower_check = start_check
                upper_check = end_check
                lower_dt_seed = start_dt
                upper_dt_seed = end_dt
                if normalized_roi and not object_present_at_end and candidate_supports_presence(end_check):
                    refined_end = refine_candidate_anchor(end_check, "range_end_refine", 0.21)
                    if refined_end is not None:
                        end_check = refined_end
                        object_present_at_end = bool(end_check.get("present")) or candidate_supports_presence(end_check)
                if normalized_roi and not object_present_at_end:
                    sweep_ratios = (0.20, 0.35, 0.50, 0.65, 0.80)
                    last_absent_check = start_check
                    for idx, sweep_ratio in enumerate(sweep_ratios, start=1):
                        sweep_dt = start_dt + ((end_dt - start_dt) * sweep_ratio)
                        sweep_check = run_check(
                            sweep_dt,
                            f"sweep_{idx:02d}_{int(round(sweep_ratio * 100)):02d}",
                            0.20 + (0.12 * idx),
                        )
                        if bool(sweep_check.get("present")) or candidate_supports_presence(sweep_check):
                            object_present_at_end = True
                            upper_check = sweep_check
                            upper_dt_seed = check_timestamp_dt(sweep_check) or sweep_dt
                            lower_check = last_absent_check
                            lower_dt_seed = check_timestamp_dt(last_absent_check) or start_dt
                            break
                        last_absent_check = sweep_check

                status = "unknown"
                estimated_window: dict[str, Any] | None = None

                if object_present_at_start:
                    status = "present_at_range_start"
                    estimated_window = {
                        "startDt": None,
                        "endDt": _dt_to_payload(start_dt),
                        "startOffsetSeconds": None,
                        "endOffsetSeconds": 0.0,
                        "confidence": "bounded_after",
                        "note": "The object is already present at the start of the range; it most likely appeared before startDt.",
                    }
                elif not object_present_at_end:
                    status = "not_present_at_range_end"
                    estimated_window = None
                else:
                    lower_dt = lower_dt_seed
                    upper_dt = upper_dt_seed
                    for iteration in range(iterations_limit):
                        if _job_cancel_requested(job_id):
                            raise _JobCancelled()
                        window_seconds = (upper_dt - lower_dt).total_seconds()
                        if window_seconds <= target_seconds:
                            break
                        bracket_state = {
                            "startDt": _dt_to_payload(lower_dt),
                            "endDt": _dt_to_payload(upper_dt),
                            "startOffsetSeconds": _offset_seconds(start_dt, lower_dt),
                            "endOffsetSeconds": _offset_seconds(start_dt, upper_dt),
                            "durationSeconds": round(window_seconds, 2),
                        }
                        mid_dt = lower_dt + ((upper_dt - lower_dt) / 2)
                        ratio = 0.22 + (0.70 * ((iteration + 1) / iterations_limit))
                        mid_check = run_check(mid_dt, f"binary_{iteration + 1:02d}", ratio)
                        if bool(mid_check.get("present")) or (normalized_roi and candidate_supports_presence(mid_check)):
                            upper_dt = mid_dt
                            upper_check = mid_check
                        else:
                            lower_dt = mid_dt
                            lower_check = mid_check

                    status = "bounded"
                    estimated_window = {
                        "startDt": _dt_to_payload(lower_dt),
                        "endDt": _dt_to_payload(upper_dt),
                        "startOffsetSeconds": _offset_seconds(start_dt, lower_dt),
                        "endOffsetSeconds": _offset_seconds(start_dt, upper_dt),
                        "durationSeconds": round((upper_dt - lower_dt).total_seconds(), 2),
                        "confidence": "bounded_by_binary_search",
                    }

                candidate_window: dict[str, Any] | None = None
                if estimated_window and estimated_window.get("startDt") and estimated_window.get("endDt"):
                    candidate_start_dt = _parse_iso_dt(str(estimated_window["startDt"]))
                    candidate_end_dt = _parse_iso_dt(str(estimated_window["endDt"]))
                    binary_candidate_start_dt = candidate_start_dt
                    binary_candidate_end_dt = candidate_end_dt
                    lower_probe_window = lower_check.get("probeWindow") if isinstance(lower_check.get("probeWindow"), dict) else {}
                    upper_probe_window = upper_check.get("probeWindow") if isinstance(upper_check.get("probeWindow"), dict) else {}
                    try:
                        lower_probe_start_dt = _parse_iso_dt(str(lower_probe_window.get("startDt") or ""))
                    except Exception:
                        lower_probe_start_dt = None
                    try:
                        upper_probe_end_dt = _parse_iso_dt(str(upper_probe_window.get("endDt") or ""))
                    except Exception:
                        upper_probe_end_dt = None
                    if lower_probe_start_dt and lower_probe_start_dt < candidate_start_dt:
                        candidate_start_dt = lower_probe_start_dt
                    if upper_probe_end_dt and upper_probe_end_dt > candidate_end_dt:
                        candidate_end_dt = upper_probe_end_dt
                    original_candidate_seconds = max(0.0, (candidate_end_dt - candidate_start_dt).total_seconds())
                    candidate_warnings: list[str] = []
                    original_estimated_window: dict[str, Any] | None = None
                    if original_candidate_seconds > STATIC_DISCOVERY_MAX_SAFE_CANDIDATE_WINDOW_SECONDS:
                        original_estimated_window = dict(estimated_window)
                        candidate_warnings.append(
                            "La ventana estimada excede el rango seguro configurado; "
                            "se devuelve una ventana candidata acotada sin descargar el rango completo."
                        )
                        candidate_start_dt = max(
                            candidate_start_dt,
                            candidate_end_dt - timedelta(seconds=STATIC_DISCOVERY_MAX_SAFE_CANDIDATE_WINDOW_SECONDS),
                        )
                    candidate_seconds = max(0.0, (candidate_end_dt - candidate_start_dt).total_seconds())
                    candidate_window = {
                        "startDt": _dt_to_payload(candidate_start_dt),
                        "endDt": _dt_to_payload(candidate_end_dt),
                        "startOffsetSeconds": _offset_seconds(start_dt, candidate_start_dt),
                        "endOffsetSeconds": _offset_seconds(start_dt, candidate_end_dt),
                        "durationSeconds": round(candidate_seconds, 2),
                        "preAppearanceCheck": lower_check,
                        "postAppearanceCheck": upper_check,
                        "binaryCenterWindow": {
                            "startDt": _dt_to_payload(binary_candidate_start_dt),
                            "endDt": _dt_to_payload(binary_candidate_end_dt),
                            "startOffsetSeconds": _offset_seconds(start_dt, binary_candidate_start_dt),
                            "endOffsetSeconds": _offset_seconds(start_dt, binary_candidate_end_dt),
                            "durationSeconds": round(
                                max(0.0, (binary_candidate_end_dt - binary_candidate_start_dt).total_seconds()),
                                2,
                            ),
                        },
                        "edgeProbeWindow": {
                            "startDt": _dt_to_payload(candidate_start_dt),
                            "endDt": _dt_to_payload(candidate_end_dt),
                            "startOffsetSeconds": _offset_seconds(start_dt, candidate_start_dt),
                            "endOffsetSeconds": _offset_seconds(start_dt, candidate_end_dt),
                            "durationSeconds": round(candidate_seconds, 2),
                        },
                        "nextStep": "run_deep_search_in_candidate_window",
                        "safeWindowPolicy": {
                            "maxCandidateWindowSeconds": STATIC_DISCOVERY_MAX_SAFE_CANDIDATE_WINDOW_SECONDS,
                            "fullRangeDownloadAllowed": False,
                        },
                    }
                    if original_estimated_window:
                        candidate_window["originalEstimatedWindow"] = original_estimated_window
                    if candidate_warnings:
                        candidate_window["warnings"] = candidate_warnings

                suggested_action: dict[str, Any]
                if status == "present_at_range_start":
                    suggested_action = {
                        "type": "expand_backward",
                        "label": "The object was already there at the start - search backwards",
                        "recommendedMinutes": 30,
                        "reason": "To find who left it we need a start without the object and an end with it.",
                    }
                elif status == "not_present_at_range_end":
                    suggested_action = {
                        "type": "review_motion_candidates",
                        "label": "Review motion candidates or widen the range",
                        "recommendedMinutes": 30,
                        "reason": "The object was not confirmed at the end of the range. These are visual candidates for manual review.",
                    }
                elif candidate_window:
                    suggested_action = {
                        "type": "confirm_candidate_window",
                        "label": "Confirm the window found",
                        "reason": "A usable time transition was found, so the short clip can be analyzed.",
                    }
                else:
                    suggested_action = {
                        "type": "adjust_roi_or_range",
                        "label": "Adjust the ROI or the range",
                        "reason": "The system did not get a reliable transition with the current data.",
                    }

                result_payload: dict[str, Any] = {
                    "job_id": job_id,
                    "vendor": normalized_vendor,
                    "case_name": caseName,
                    "mode": "static_object_discovery",
                    "investigation_context": {
                        "vendor": normalized_vendor,
                        "host": resolved_host,
                        "httpPort": resolved_http_port,
                        "sdkPort": resolved_sdk_port,
                        "nvrName": resolved_nvr_name,
                        "nvrId": str(nvrId or "").strip(),
                        "logicalChannel": int(logicalChannel),
                        "cameraId": str(cameraId or "").strip(),
                        "cameraName": str(cameraName or "").strip(),
                        "username": resolved_user,
                    },
                    "next_step": suggested_action["type"],
                    "suggestedAction": suggested_action,
                    "static_discovery": {
                        "strategy": "roi_temporal_change_plus_visual_similarity_microclips"
                        if normalized_roi
                        else "temporal_binary_search_microclips_similarity_fallback",
                        "acquisition": "microclip_probe",
                        "range": {
                            "startDt": _dt_to_payload(start_dt),
                            "endDt": _dt_to_payload(end_dt),
                            "durationSeconds": round(total_range_seconds, 2),
                        },
                        "settings": {
                            "similarityThreshold": float(similarityThreshold or 0.58),
                            "microclipSeconds": clip_seconds,
                            "targetWindowSeconds": target_seconds,
                            "maxIterations": iterations_limit,
                            "representativeFrames": representative_frame_count,
                            "roi": normalized_roi,
                            "roiPolicy": "user_marked_normalized_roi" if normalized_roi else "no_roi_similarity_fallback",
                            "changeThreshold": 0.14,
                            "combinedThreshold": 0.52,
                            "maxSafeCandidateWindowSeconds": STATIC_DISCOVERY_MAX_SAFE_CANDIDATE_WINDOW_SECONDS,
                            "longRangePolicy": "microclips_only_never_download_full_range",
                        },
                        "checks": checks,
                        "objectPresentAtStart": object_present_at_start,
                        "objectPresentAtEnd": object_present_at_end,
                        "estimatedAppearanceWindow": estimated_window,
                        "candidateWindow": candidate_window,
                        "suggestedAction": suggested_action,
                        "status": status,
                        "source_context": {
                            "vendor": normalized_vendor,
                            "host": resolved_host,
                            "httpPort": resolved_http_port,
                            "sdkPort": resolved_sdk_port,
                            "nvrName": resolved_nvr_name,
                            "nvrId": str(nvrId or "").strip(),
                            "logicalChannel": int(logicalChannel),
                            "cameraId": str(cameraId or "").strip(),
                            "cameraName": str(cameraName or "").strip(),
                            "username": resolved_user,
                        },
                    },
                    "checks": checks,
                    "objectPresentAtStart": object_present_at_start,
                    "objectPresentAtEnd": object_present_at_end,
                    "estimatedAppearanceWindow": estimated_window,
                    "candidateWindow": candidate_window,
                    "suggestedAction": suggested_action,
                }

                result_payload = _rewrite_paths_to_urls(job, result_payload)
                try:
                    with (discovery_dir / "result_full.json").open("w", encoding="utf-8") as file:
                        json.dump(result_payload, file, indent=2, ensure_ascii=False)
                except Exception:
                    pass
                static_discovery = result_payload.get("static_discovery")
                if isinstance(static_discovery, dict):
                    light_checks = [
                        _lighten_static_check(check)
                        for check in static_discovery.get("checks", [])
                        if isinstance(check, dict)
                    ]
                    static_discovery["checks"] = light_checks
                    static_discovery["candidateWindow"] = _lighten_static_candidate_window(
                        static_discovery.get("candidateWindow")
                    )
                    result_payload["static_discovery"] = static_discovery
                    result_payload["checks"] = light_checks
                    result_payload["candidateWindow"] = static_discovery.get("candidateWindow")
                try:
                    with (discovery_dir / "result.json").open("w", encoding="utf-8") as file:
                        json.dump(result_payload, file, indent=2, ensure_ascii=False)
                except Exception:
                    pass
                _record_job_metric(
                    job_id,
                    "static_discovery_total",
                    time.perf_counter() - runner_started,
                    status="done",
                    checks=len(checks),
                )
                with JOBS_LOCK:
                    job2 = JOBS.get(job_id)
                    if not job2:
                        return
                    job2.status = "done"
                    job2.stage = "done"
                    job2.detail = "Static temporal discovery complete."
                    job2.progress = 1.0
                    job2.result = result_payload
                    job2.updated_at = _now_iso()
                    _persist_job_state(job2)
        except _JobCancelled:
            _record_job_metric(
                job_id,
                "static_discovery_total",
                time.perf_counter() - runner_started,
                status="cancelled",
            )
            with JOBS_LOCK:
                job2 = JOBS.get(job_id)
                if job2:
                    job2.status = "cancelled"
                    job2.stage = "cancelled"
                    job2.detail = "Search cancelled. The probes already downloaded are kept."
                    job2.progress = min(float(job2.progress or 0.0), 0.99)
                    job2.updated_at = _now_iso()
                    _persist_job_state(job2)
        except Exception as exc:
            _record_job_metric(
                job_id,
                "static_discovery_total",
                time.perf_counter() - runner_started,
                status="error",
            )
            # "Static temporal discovery failed." no le sirve a nadie. Si sabemos
            # que sonda fallo y que respondio el equipo, lo decimos.
            failure_payload: dict[str, Any] | None = None
            if isinstance(exc, _ProbeDownloadError):
                moment = ""
                if exc.attempts:
                    moment = str(exc.attempts[0].get("startDt") or "")
                detail_message = (
                    f"Could not download the {moment or exc.label} microclip on channel "
                    f"{exc.channel} after {len(exc.attempts)} attempt(s). "
                    "The NVR may have no recording at that moment."
                )
                failure_payload = {
                    "kind": "probe_download",
                    "probeLabel": exc.label,
                    "channel": exc.channel,
                    "requestedStart": moment,
                    "attempts": exc.attempts,
                    "vendorError": str(exc),
                }
            else:
                detail_message = "Static temporal discovery failed."
                failure_payload = {"kind": "unexpected", "vendorError": str(exc)}
            with JOBS_LOCK:
                job2 = JOBS.get(job_id)
                if job2:
                    job2.status = "error"
                    job2.stage = "error"
                    job2.detail = detail_message
                    job2.error = str(exc)
                    job2.failure = failure_payload
                    job2.progress = min(float(job2.progress or 0.0), 0.99)
                    job2.updated_at = _now_iso()
                    _persist_job_state(job2)

    background.add_task(runner)
    return {"jobId": job_id}


@app.post("/api/investigation/first-appearance")
async def start_first_appearance(
    request: Request,
    background: BackgroundTasks,
    vendor: str = Form(...),
    host: str = Form(...),
    httpPort: int = Form(0),
    sdkPort: int = Form(...),
    nvrName: str = Form(""),
    nvrId: str = Form(""),
    # Optional: el frontend (React) puede NO enviar username/password.
    # Con default "" FastAPI no lo marca como "required" (evita HTTP 422)
    # y nosotros lo resolvemos desde `nvr_profiles.local.json`.
    username: str = Form(""),
    password: str | None = Form(None),
    cameraId: str = Form(""),
    cameraName: str = Form(""),
    logicalChannel: int = Form(...),
    startDt: str = Form(...),
    endDt: str = Form(...),
    caseName: str = Form("first-appearance"),
    coarseStepSeconds: float = Form(8),
    refineStepSeconds: float = Form(1),
    investigationRadius: float = Form(25),
    similarityThreshold: float = Form(0.58),
    deferDeepSearch: bool = Form(False),
    allowLongClip: bool = Form(False),
    maxInitialClipSeconds: float = Form(300),
    queryImage: UploadFile = File(...),
) -> dict[str, Any]:
    resolved_vendor = str(vendor or "").strip()
    resolved_host = str(host or "").strip()
    resolved_http_port = int(httpPort or 0)
    resolved_sdk_port = int(sdkPort or 0)
    resolved_nvr_name = str(nvrName or "").strip()

    backend_profile = _load_backend_nvr_profile(nvrId)
    if backend_profile:
        resolved_vendor = str(backend_profile.get("brand") or resolved_vendor or "").strip()
        resolved_host = str(backend_profile.get("host") or resolved_host or "").strip()
        resolved_http_port = int(backend_profile.get("httpPort") or resolved_http_port or 0)
        resolved_sdk_port = int(backend_profile.get("sdkPort") or resolved_sdk_port or 0)
        resolved_nvr_name = str(backend_profile.get("name") or resolved_nvr_name or "").strip()

    normalized_vendor = _normalize_vendor(resolved_vendor)
    if normalized_vendor not in ("hikvision", "dahua"):
        raise HTTPException(status_code=400, detail=f"Vendor no soportado: {resolved_vendor or vendor}")

    # Credentials: React normalmente NO envía username/password (por seguridad).
    # Intentamos resolverlos desde el archivo local de perfiles.
    resolved_user, resolved_pass = _resolve_nvr_credentials(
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
            detail=(
                "Faltan credenciales del NVR (username/password). "
                "Para el MVP, agrega el NVR a nvr_profiles.local.json o envía username/password en el request."
            ),
        )

    try:
        start_dt = _parse_iso_dt(startDt)
        end_dt = _parse_iso_dt(endDt)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid dates: {exc}") from exc
    if end_dt <= start_dt:
        raise HTTPException(status_code=400, detail="endDt must be later than startDt.")
    now_local = _latest_searchable_moment()
    if start_dt > now_local or end_dt > now_local:
        raise HTTPException(
            status_code=400,
            detail="Pick a date and time in the past. We cannot search future recordings.",
        )
    requested_seconds = (end_dt - start_dt).total_seconds()
    requested_max_initial = max(60.0, float(maxInitialClipSeconds or FIRST_APPEARANCE_MAX_INITIAL_CLIP_SECONDS))
    max_clip_seconds = min(requested_max_initial, FIRST_APPEARANCE_MAX_INITIAL_CLIP_SECONDS)
    if requested_seconds > max_clip_seconds:
        raise HTTPException(
            status_code=400,
            detail=(
                "El barrido inicial no puede descargar rangos largos. "
                f"Rango solicitado: {requested_seconds / 60:.1f} min; límite: {max_clip_seconds / 60:.1f} min. "
                "Usa el modo Objeto abandonado/static-object-discovery para rangos largos."
            ),
        )

    job_id = uuid.uuid4().hex
    job_dir = OUTPUT_ROOT / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    inputs_dir = job_dir / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)

    # Save query image
    query_path = inputs_dir / "query.jpg"
    content = await queryImage.read()
    if not content:
        raise HTTPException(status_code=400, detail="queryImage is empty.")
    query_path.write_bytes(content)

    base_url = _resolve_public_api_base(request)

    job = JobState(
        job_id=job_id,
        created_at=_now_iso(),
        updated_at=_now_iso(),
        status="running",
        stage="prepare",
        detail="Job creado. Iniciando...",
        progress=0.02,
        base_url=base_url,
        job_dir=job_dir,
    )
    with JOBS_LOCK:
        JOBS[job_id] = job
        _persist_job_state(job)

    def runner() -> None:
        # The runner needs the query path inside the job directory; we pass it through the job_dir.
        try:
            with JOBS_LOCK:
                job_ref = JOBS.get(job_id)
            if job_ref is None:
                return

            # Local re-implementation of the pipeline (now that query exists).
            with ENGINE_LOCK:
                downloads_dir = job_dir / "downloads"
                scans_dir = job_dir / "scans"
                deep_dir = job_dir / "deep"
                downloads_dir.mkdir(parents=True, exist_ok=True)
                scans_dir.mkdir(parents=True, exist_ok=True)
                deep_dir.mkdir(parents=True, exist_ok=True)

                def on_progress(stage: str, detail: str, ratio: float) -> None:
                    base = 0.0
                    span = 1.0
                    if stage in ("download", "server_download", "transfer", "normalize"):
                        base, span = 0.05, 0.40
                    elif stage in ("barrido inicial", "coarse"):
                        base, span = 0.45, 0.18
                    elif stage in ("refinamiento", "refine"):
                        base, span = 0.63, 0.12
                    elif stage in ("deep", "deep_analysis"):
                        base, span = 0.78, 0.20
                    progress = base + (span * max(0.0, min(1.0, float(ratio))))
                    _update_job(job_id, stage=stage, detail=detail, progress=progress)

                _update_job(job_id, stage="download", detail="Downloading clip from the NVR (via bridge)...", progress=0.06)
                if normalized_vendor == "hikvision":
                    bridge = HikvisionBridgeSettings(
                        ssh_host=runtime_config.REMOTE_BRIDGE_HOST,
                        ssh_user=runtime_config.REMOTE_BRIDGE_USER,
                        ssh_key_path=runtime_config.SSH_KEY_PATH,
                        remote_python=runtime_config.REMOTE_BRIDGE_PYTHON,
                        local_download_dir=downloads_dir,
                    )
                    clip_result = download_clip_via_bridge(
                        bridge=bridge,
                        host=resolved_host,
                        sdk_port=int(resolved_sdk_port),
                        username=resolved_user,
                        password=resolved_pass,
                        logical_channel=int(logicalChannel),
                        start_dt=start_dt,
                        end_dt=end_dt,
                        local_target_dir=downloads_dir,
                        normalize_for_review=False,
                        progress_callback=lambda s, d: on_progress(s, d, 0.5),
                    )
                else:
                    bridge = DahuaRemoteBridgeSettings(
                        ssh_host=runtime_config.REMOTE_BRIDGE_HOST,
                        ssh_user=runtime_config.REMOTE_BRIDGE_USER,
                        ssh_key_path=runtime_config.SSH_KEY_PATH,
                        remote_python=runtime_config.REMOTE_BRIDGE_PYTHON,
                        remote_sdk_dir=runtime_config.DAHUA_REMOTE_SDK_DIR,
                    )
                    clip_result = _download_dahua_investigation_clip(
                        bridge=bridge,
                        host=resolved_host,
                        sdk_port=int(resolved_sdk_port),
                        username=resolved_user,
                        password=resolved_pass,
                        logical_channel=int(logicalChannel),
                        start_dt=start_dt,
                        end_dt=end_dt,
                        local_target_dir=downloads_dir,
                        nvr_id=str(nvrId or "").strip(),
                        nvr_name=resolved_nvr_name,
                        camera_id=str(cameraId or "").strip(),
                        camera_name=str(cameraName or "").strip(),
                        progress_callback=lambda s, d: on_progress(s, d, 0.5),
                    )

                clip_path = Path(clip_result["final_local_path"])
                on_progress("normalize", "Preparing clip for local analysis...", 0.15)
                clip_path = ensure_analysis_clip(clip_path, output_dir=downloads_dir)
                on_progress("normalize", "Clip ready for analysis.", 1.0)

                coarse_report = quick_scan_clip(
                    query_path=query_path,
                    video_path=clip_path,
                    output_dir=scans_dir / "coarse_scan",
                    sample_every_seconds=float(coarseStepSeconds),
                    similarity_threshold=float(similarityThreshold),
                    stage_label="barrido inicial",
                    keep_top=12,
                    time_offset_seconds=0.0,
                    on_progress=on_progress,
                )
                if not coarse_report.get("earliest_hit"):
                    raise RuntimeError("I did not find the object in the selected range.")

                coarse_first = coarse_report["earliest_hit"]
                duration_seconds = float(coarse_report.get("duration_seconds", 0.0) or 0.0)
                coarse_start = max(0.0, float(coarse_first["absolute_seconds"]) - (float(coarseStepSeconds) * 2))
                coarse_end = min(duration_seconds, float(coarse_first["absolute_seconds"]) + float(coarseStepSeconds))
                refine_segment_path = extract_video_segment(
                    source_video=clip_path,
                    output_video=scans_dir / "refine_segment.mp4",
                    start_seconds=coarse_start,
                    end_seconds=coarse_end,
                )

                refine_report = quick_scan_clip(
                    query_path=query_path,
                    video_path=refine_segment_path,
                    output_dir=scans_dir / "refine_scan",
                    sample_every_seconds=float(refineStepSeconds),
                    similarity_threshold=float(similarityThreshold),
                    stage_label="refinamiento",
                    keep_top=8,
                    time_offset_seconds=float(coarse_start),
                    on_progress=on_progress,
                )
                refined_first = refine_report.get("earliest_hit") or coarse_first

                result_payload: dict[str, Any] = {
                    "job_id": job_id,
                    "vendor": normalized_vendor,
                    "case_name": caseName,
                    "mode": "initial_scan" if deferDeepSearch else "full_pipeline",
                    "clip": {
                        "path": str(clip_path),
                        "duration_seconds": duration_seconds,
                    },
                    "coarse_report": coarse_report,
                    "refine_report": refine_report,
                    "refined_first": refined_first,
                    "investigation_context": {
                        "vendor": normalized_vendor,
                        "host": resolved_host,
                        "httpPort": resolved_http_port,
                        "sdkPort": resolved_sdk_port,
                        "nvrName": resolved_nvr_name,
                        "nvrId": str(nvrId or "").strip(),
                        "logicalChannel": int(logicalChannel),
                        "cameraId": str(cameraId or "").strip(),
                        "cameraName": str(cameraName or "").strip(),
                        "username": resolved_user,
                    },
                }
                if deferDeepSearch:
                    result_payload["next_step"] = "confirm_object"
                else:
                    radius = float(investigationRadius)
                    deep_start = max(0.0, float(refined_first["absolute_seconds"]) - radius)
                    deep_end = min(duration_seconds, float(refined_first["absolute_seconds"]) + radius)
                    deep_segment_path = extract_video_segment(
                        source_video=clip_path,
                        output_video=deep_dir / "deep_segment.mp4",
                        start_seconds=deep_start,
                        end_seconds=deep_end,
                    )
                    deep_report = run_deep_analysis(
                        query_path=query_path,
                        video_path=deep_segment_path,
                        output_dir=deep_dir / "analysis",
                        similarity_threshold=float(similarityThreshold),
                        frame_step=2,
                        person_trigger_mode="always",
                        person_detection_frame_step=DEEP_PERSON_DETECTION_FRAME_STEP,
                        preview_callback_sample_interval=3,
                        max_results=6,
                        save_annotated_video=DEEP_SAVE_ANNOTATED_VIDEO,
                        early_stop_on_person_match=True,
                        on_progress=on_progress,
                    )
                    deep_matches, first_match = _enrich_deep_matches(deep_report, deep_start=deep_start)
                    if deep_matches:
                        deep_report["matches"] = deep_matches
                    if first_match:
                        deep_report["first_match"] = first_match
                    result_payload["deep"] = deep_report
                    result_payload["first_match"] = first_match or {}
                    result_payload["object_moment_clip"] = _build_object_moment_clip_payload(
                        deep_segment_path=deep_segment_path,
                        window_start_seconds=deep_start,
                        window_end_seconds=deep_end,
                        first_match=first_match,
                    )

                result_payload = _rewrite_paths_to_urls(job, result_payload)

                with JOBS_LOCK:
                    job2 = JOBS.get(job_id)
                    if not job2:
                        return
                    job2.status = "done"
                    job2.stage = "done"
                    job2.detail = "Listo."
                    job2.progress = 1.0
                    job2.result = result_payload
                    job2.updated_at = _now_iso()
                    _persist_job_state(job2)
        except Exception as exc:
            with JOBS_LOCK:
                job2 = JOBS.get(job_id)
                if job2:
                    job2.status = "error"
                    job2.stage = "error"
                    job2.detail = "The job failed."
                    job2.error = str(exc)
                    job2.progress = min(float(job2.progress or 0.0), 0.99)
                    job2.updated_at = _now_iso()
                    _persist_job_state(job2)

    background.add_task(runner)
    return {"jobId": job_id}


@app.post("/api/investigation/jobs/{job_id}/deep-search")
def start_deep_search(
    job_id: str,
    payload: DeepSearchRequest,
    background: BackgroundTasks,
) -> dict[str, Any]:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        if job.status == "running":
            raise HTTPException(status_code=409, detail="The job is still running.")
        result_payload = dict(job.result or {})
        job_dir = job.job_dir

    static_source_context = _get_static_source_context(result_payload)
    selected_hit = _pick_hit_from_result(
        result_payload,
        selected_hit_index=payload.selectedHitIndex,
        selected_absolute_seconds=payload.selectedAbsoluteSeconds,
    )
    static_check = _pick_static_check_from_result(
        result_payload,
        selected_check_index=payload.selectedCheckIndex,
        selected_hit_index=payload.selectedHitIndex,
        selected_absolute_seconds=payload.selectedAbsoluteSeconds,
    )
    clip = result_payload.get("clip") or {}
    clip_path = Path(str(clip.get("path") or "").strip()) if str(clip.get("path") or "").strip() else None

    static_candidate_window = _static_candidate_window_from_result(result_payload)
    prefer_static_window = bool(payload.preferWindow and static_candidate_window and static_source_context)
    if prefer_static_window:
        selected_hit = _build_static_transition_hit_from_result(result_payload) or selected_hit

    if (not clip_path or not clip_path.exists()) and not static_source_context:
        raise HTTPException(
            status_code=400,
            detail="No valid base clip to deepen. Run the initial sweep or the static discovery again.",
        )
    if not selected_hit and not (payload.preferWindow and static_candidate_window):
        raise HTTPException(status_code=400, detail="No useful hit to launch the deep search.")

    query_path = job_dir / "inputs" / "query.jpg"
    if not query_path.exists():
        raise HTTPException(status_code=400, detail="Could not find the query image attached to this job.")

    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        job.status = "running"
        job.stage = "deep_prepare"
        job.detail = "Object confirmed. Preparing deep search..."
        job.progress = 0.78
        job.updated_at = _now_iso()

    def runner() -> None:
        runner_started = time.perf_counter()
        try:
            with ENGINE_LOCK:
                deep_dir = job_dir / "deep"
                deep_dir.mkdir(parents=True, exist_ok=True)
                live_preview_path = deep_dir / "analysis" / "live_preview.jpg"
                live_preview_callback = _make_live_preview_callback(live_preview_path)

                def on_progress(stage: str, detail: str, ratio: float) -> None:
                    base, span = 0.78, 0.20
                    progress = base + (span * max(0.0, min(1.0, float(ratio))))
                    _update_job(job_id, stage=stage, detail=detail, progress=progress)
                    live_payload = dict(result_payload)
                    live_payload["deepLive"] = {
                        "stage": stage,
                        "detail": detail,
                        "progress": round(progress, 4),
                        "previewPath": str(live_preview_path),
                        "previewUrl": _artifact_url(job, live_preview_path.relative_to(job.job_dir)),
                        "updatedAt": _now_iso(),
                    }
                    _update_job_partial(job_id, _rewrite_paths_to_urls(job, live_payload))

                source_clip_path = clip_path if clip_path and clip_path.exists() else None
                source_clip_start_offset = 0.0
                source_clip_end_offset = float(clip.get("duration_seconds", 0.0) or 0.0)
                selected_relative_seconds = float(
                    selected_hit.get("absolute_seconds", selected_hit.get("timestamp_seconds", 0.0)) or 0.0
                ) if selected_hit else 0.0
                source_analysis_mode = "initial_clip"

                if source_clip_path is None and static_source_context:
                    source_analysis_mode = "static_discovery_clip"
                    downloads_dir = deep_dir / "source_window"
                    downloads_dir.mkdir(parents=True, exist_ok=True)

                    window_start_dt = None
                    window_end_dt = None
                    window_start_offset = 0.0
                    window_end_offset = 0.0
                    fallback_clip_url = ""
                    fallback_clip_start_dt = None
                    fallback_clip_end_dt = None
                    range_start_dt = None
                    range_end_dt = None
                    static_range = (
                        result_payload.get("static_discovery", {}).get("range")
                        if isinstance(result_payload.get("static_discovery"), dict)
                        else {}
                    )
                    if isinstance(static_range, dict):
                        range_start_dt = _parse_optional_dt(static_range.get("startDt"))
                        range_end_dt = _parse_optional_dt(static_range.get("endDt"))

                    selected_absolute_seconds = None
                    if selected_hit:
                        try:
                            selected_absolute_seconds = float(
                                selected_hit.get("absolute_seconds", selected_hit.get("timestamp_seconds", 0.0)) or 0.0
                            )
                        except Exception:
                            selected_absolute_seconds = None

                    if prefer_static_window and static_candidate_window:
                        candidate_start_dt = _parse_optional_dt(static_candidate_window.get("startDt"))
                        candidate_end_dt = _parse_optional_dt(static_candidate_window.get("endDt"))
                        if candidate_start_dt and candidate_end_dt and candidate_end_dt > candidate_start_dt:
                            before_seconds, after_seconds = _person_context_window_seconds(payload.investigationRadius)
                            window_start_dt = candidate_start_dt - timedelta(seconds=before_seconds)
                            window_end_dt = candidate_end_dt + timedelta(seconds=after_seconds)
                            if range_start_dt:
                                window_start_dt = max(range_start_dt, window_start_dt)
                            if range_end_dt:
                                window_end_dt = min(range_end_dt, window_end_dt)
                            if range_start_dt:
                                window_start_offset = max(0.0, (window_start_dt - range_start_dt).total_seconds())
                                window_end_offset = max(window_start_offset, (window_end_dt - range_start_dt).total_seconds())
                            else:
                                window_start_offset = float(static_candidate_window.get("startOffsetSeconds", 0.0) or 0.0)
                                window_end_offset = float(static_candidate_window.get("endOffsetSeconds", 0.0) or 0.0)

                    if not prefer_static_window and range_start_dt and selected_absolute_seconds is not None:
                        before_seconds, after_seconds = _person_context_window_seconds(payload.investigationRadius)
                        anchor_dt = range_start_dt + timedelta(seconds=max(0.0, selected_absolute_seconds))
                        window_start_dt = anchor_dt - timedelta(seconds=before_seconds)
                        window_end_dt = anchor_dt + timedelta(seconds=after_seconds)
                        if range_start_dt:
                            window_start_dt = max(range_start_dt, window_start_dt)
                        if range_end_dt:
                            window_end_dt = min(range_end_dt, window_end_dt)
                        window_start_offset = max(0.0, (window_start_dt - range_start_dt).total_seconds())
                        window_end_offset = max(window_start_offset, (window_end_dt - range_start_dt).total_seconds())

                    if (not window_start_dt or not window_end_dt or window_end_dt <= window_start_dt) and static_candidate_window:
                        window_start_dt = _parse_optional_dt(static_candidate_window.get("startDt"))
                        window_end_dt = _parse_optional_dt(static_candidate_window.get("endDt"))
                        window_start_offset = float(static_candidate_window.get("startOffsetSeconds", 0.0) or 0.0)
                        window_end_offset = float(static_candidate_window.get("endOffsetSeconds", 0.0) or 0.0)
                        if (window_start_offset <= 0.0 and window_end_offset <= 0.0) and isinstance(
                            static_source_context, dict
                        ):
                            if range_start_dt and window_start_dt and window_end_dt:
                                window_start_offset = max(0.0, (window_start_dt - range_start_dt).total_seconds())
                                window_end_offset = max(0.0, (window_end_dt - range_start_dt).total_seconds())

                    if not window_start_dt or not window_end_dt or window_end_dt <= window_start_dt:
                        if isinstance(static_check, dict):
                            clip_info = static_check.get("clip") if isinstance(static_check.get("clip"), dict) else {}
                            probe_window = (
                                static_check.get("probeWindow") if isinstance(static_check.get("probeWindow"), dict) else {}
                            )
                            fallback_clip_url = str(clip_info.get("url") or "")
                            fallback_clip_start_dt = _parse_optional_dt(
                                clip_info.get("start_dt") or probe_window.get("startDt")
                            )
                            fallback_clip_end_dt = _parse_optional_dt(
                                clip_info.get("end_dt") or probe_window.get("endDt")
                            )
                            window_start_dt = fallback_clip_start_dt
                            window_end_dt = fallback_clip_end_dt
                            window_start_offset = float(probe_window.get("startOffsetSeconds", 0.0) or 0.0)
                            window_end_offset = float(probe_window.get("endOffsetSeconds", 0.0) or 0.0)

                    if not window_start_dt or not window_end_dt or window_end_dt <= window_start_dt:
                        raise RuntimeError("No valid window to deepen from the static discovery.")

                    fallback_artifact = _resolve_job_artifact_path(job, fallback_clip_url) if fallback_clip_url else None
                    can_reuse_fallback = (
                        fallback_artifact
                        and fallback_artifact.exists()
                        and fallback_clip_start_dt
                        and fallback_clip_end_dt
                        and fallback_clip_start_dt <= window_start_dt
                        and fallback_clip_end_dt >= window_end_dt
                    )
                    if can_reuse_fallback:
                        source_clip_path = _prefer_native_clip_variant(fallback_artifact)
                    else:
                        resolved_vendor = _normalize_vendor(str(static_source_context.get("vendor") or result_payload.get("vendor") or ""))
                        resolved_host = str(static_source_context.get("host") or "").strip()
                        resolved_sdk_port = int(static_source_context.get("sdkPort") or 0)
                        resolved_nvr_name = str(static_source_context.get("nvrName") or "").strip()
                        resolved_nvr_id = str(static_source_context.get("nvrId") or "").strip()
                        resolved_logical_channel = int(static_source_context.get("logicalChannel") or 1)
                        resolved_camera_id = str(static_source_context.get("cameraId") or "").strip()
                        resolved_camera_name = str(static_source_context.get("cameraName") or "").strip()
                        resolved_username, resolved_password = _resolve_nvr_credentials(
                            nvr_id=resolved_nvr_id,
                            nvr_name=resolved_nvr_name,
                            vendor=resolved_vendor,
                            host=resolved_host,
                            http_port=int(static_source_context.get("httpPort") or 0),
                            sdk_port=resolved_sdk_port,
                            username=str(static_source_context.get("username") or ""),
                            password=None,
                        )
                        bridge = _build_investigation_bridge(resolved_vendor, downloads_dir)
                        on_progress("deep_prepare", "Downloading the window around the drop-off to associate a person...", 0.08)
                        with _measure_job_phase(
                            job_id,
                            "deep_source_download",
                            channel=resolved_logical_channel,
                            requestedSeconds=round((window_end_dt - window_start_dt).total_seconds(), 2),
                        ):
                            clip_result = _download_investigation_clip(
                                vendor=resolved_vendor,
                                bridge=bridge,
                                host=resolved_host,
                                sdk_port=resolved_sdk_port,
                                username=resolved_username,
                                password=resolved_password,
                                logical_channel=resolved_logical_channel,
                                start_dt=window_start_dt,
                                end_dt=window_end_dt,
                                local_target_dir=downloads_dir,
                                nvr_id=resolved_nvr_id,
                                nvr_name=resolved_nvr_name,
                                camera_id=resolved_camera_id,
                                camera_name=resolved_camera_name,
                                progress_callback=lambda stage, detail: _update_job(job_id, stage=stage, detail=detail),
                            )
                        source_clip_path = _prefer_native_clip_variant(Path(clip_result["final_local_path"]))

                    source_clip_start_offset = max(0.0, float(window_start_offset or 0.0))
                    source_clip_end_offset = max(source_clip_start_offset, float(window_end_offset or 0.0))
                    if prefer_static_window and static_candidate_window:
                        selected_relative_seconds = max(
                            0.0,
                            (
                                float(static_candidate_window.get("startOffsetSeconds", source_clip_start_offset) or 0.0)
                                + float(static_candidate_window.get("endOffsetSeconds", source_clip_end_offset) or 0.0)
                            )
                            / 2.0
                            - source_clip_start_offset,
                        )
                    elif selected_hit:
                        selected_relative_seconds = max(
                            0.0,
                            float(selected_hit.get("absolute_seconds", selected_hit.get("timestamp_seconds", 0.0)) or 0.0)
                            - source_clip_start_offset,
                        )
                    else:
                        selected_relative_seconds = max(
                            0.0,
                            (source_clip_end_offset - source_clip_start_offset) / 2.0,
                        )

                if source_clip_path is None or not source_clip_path.exists():
                    raise RuntimeError("Could not find the source clip to run the deep search.")
                source_clip_path = _prefer_native_clip_variant(source_clip_path)

                if source_analysis_mode == "static_discovery_clip":
                    capture = cv2.VideoCapture(str(source_clip_path))
                    if not capture.isOpened():
                        raise RuntimeError(f"Could not open the confirmed short clip: {source_clip_path}")
                    source_fps = float(capture.get(cv2.CAP_PROP_FPS) or 1.0)
                    source_total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                    capture.release()
                    source_duration_seconds = (
                        float(source_total_frames) / source_fps if source_fps > 0 and source_total_frames > 0 else 0.0
                    )
                    deep_start_relative = 0.0
                    deep_end_relative = source_duration_seconds or max(
                        5.0,
                        float(source_clip_end_offset or 0.0) - float(source_clip_start_offset or 0.0),
                    )
                    if deep_end_relative <= deep_start_relative:
                        deep_end_relative = deep_start_relative + 5.0
                    source_window_start_offset = float(source_clip_start_offset)
                    source_window_end_offset = float(source_clip_end_offset)
                    source_clip_start_offset = source_window_start_offset + deep_start_relative
                    source_clip_end_offset = source_window_start_offset + deep_end_relative
                    if source_window_end_offset > 0:
                        source_clip_end_offset = min(source_clip_end_offset, source_window_end_offset)
                    on_progress("deep_prepare", "Extracting the exact clip around the confirmed object...", 0.08)
                    with _measure_job_phase(
                        job_id,
                        "deep_segment_extract",
                        requestedSeconds=round(deep_end_relative - deep_start_relative, 2),
                        mode=source_analysis_mode,
                    ):
                        deep_segment_path = extract_video_segment(
                            source_video=source_clip_path,
                            output_video=deep_dir / "deep_segment.mp4",
                            start_seconds=deep_start_relative,
                            end_seconds=deep_end_relative,
                        )
                else:
                    duration_seconds = float(clip.get("duration_seconds", 0.0) or 0.0)
                    radius = float(payload.investigationRadius or 25.0)
                    deep_start = max(0.0, selected_relative_seconds - radius)
                    deep_end = min(duration_seconds, selected_relative_seconds + radius) if duration_seconds > 0 else selected_relative_seconds + radius
                    if deep_end <= deep_start:
                        deep_end = deep_start + max(5.0, radius)
                    source_clip_start_offset = deep_start
                    source_clip_end_offset = deep_end
                    on_progress("deep_prepare", "Extracting the deep window around the confirmed hit...", 0.08)
                    with _measure_job_phase(
                        job_id,
                        "deep_segment_extract",
                        requestedSeconds=round(deep_end - deep_start, 2),
                        mode=source_analysis_mode,
                    ):
                        deep_segment_path = extract_video_segment(
                            source_video=source_clip_path,
                            output_video=deep_dir / "deep_segment.mp4",
                            start_seconds=deep_start,
                            end_seconds=deep_end,
                        )

                with _measure_job_phase(
                    job_id,
                    "deep_analysis",
                    frameStep=2,
                    personFrameStep=DEEP_PERSON_DETECTION_FRAME_STEP,
                ):
                    deep_report = run_deep_analysis(
                        query_path=query_path,
                        video_path=deep_segment_path,
                        output_dir=deep_dir / "analysis",
                        similarity_threshold=float(payload.similarityThreshold or 0.58),
                        frame_step=2,
                        person_trigger_mode="always",
                        person_detection_frame_step=DEEP_PERSON_DETECTION_FRAME_STEP,
                        preview_callback_sample_interval=3,
                        max_results=6,
                        save_annotated_video=DEEP_SAVE_ANNOTATED_VIDEO,
                        early_stop_on_person_match=True,
                        on_progress=on_progress,
                        preview_callback=live_preview_callback,
                    )
                deep_matches, first_match = _enrich_deep_matches(deep_report, deep_start=source_clip_start_offset)
                if deep_matches:
                    deep_report["matches"] = deep_matches
                if first_match:
                    deep_report["first_match"] = first_match

                next_payload = dict(result_payload)
                next_payload["mode"] = "guided_pipeline"
                next_payload["next_step"] = "confirm_person"
                next_payload["confirmed_object_hit"] = dict(selected_hit or first_match or {})
                next_payload["deep"] = deep_report
                next_payload["first_match"] = first_match or {}
                next_payload["deep_window_start"] = source_clip_start_offset
                next_payload["deep_window_end"] = source_clip_end_offset
                next_payload["object_moment_clip"] = _build_object_moment_clip_payload(
                    deep_segment_path=deep_segment_path,
                    window_start_seconds=source_clip_start_offset,
                    window_end_seconds=source_clip_end_offset,
                    first_match=first_match,
                )
                next_payload = _rewrite_paths_to_urls(job, next_payload)
                _record_job_metric(
                    job_id,
                    "deep_search_total",
                    time.perf_counter() - runner_started,
                    status="done",
                    matches=len(deep_matches or []),
                )

                with JOBS_LOCK:
                    job2 = JOBS.get(job_id)
                    if not job2:
                        return
                    job2.status = "done"
                    job2.stage = "done"
                    job2.detail = "Deep search complete."
                    job2.progress = 1.0
                    job2.result = next_payload
                    job2.updated_at = _now_iso()
                    _persist_job_state(job2)
        except Exception as exc:
            _record_job_metric(
                job_id,
                "deep_search_total",
                time.perf_counter() - runner_started,
                status="error",
            )
            with JOBS_LOCK:
                job2 = JOBS.get(job_id)
                if job2:
                    job2.status = "error"
                    job2.stage = "error"
                    job2.detail = "The deep search failed."
                    job2.error = str(exc)
                    job2.progress = min(float(job2.progress or 0.0), 0.99)
                    job2.updated_at = _now_iso()
                    _persist_job_state(job2)

    background.add_task(runner)
    return {"jobId": job_id}


@app.post("/api/investigation/jobs/{job_id}/track-person")
def track_person_in_next_camera(
    job_id: str,
    payload: TrackPersonRequest,
    background: BackgroundTasks,
) -> dict[str, Any]:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        if job.status == "running":
            raise HTTPException(status_code=409, detail="The job is still running.")
        result_payload = dict(job.result or {})
        job_dir = job.job_dir

    normalized_vendor = _normalize_vendor(payload.vendor)
    if normalized_vendor not in ("hikvision", "dahua"):
        raise HTTPException(status_code=400, detail=f"Vendor no soportado: {payload.vendor}")

    try:
        start_dt = _parse_iso_dt(payload.startDt)
        end_dt = _parse_iso_dt(payload.endDt)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid dates: {exc}") from exc
    if end_dt <= start_dt:
        raise HTTPException(status_code=400, detail="endDt must be later than startDt.")

    resolved_user, resolved_pass = _resolve_nvr_credentials(
        nvr_id=payload.nvrId,
        nvr_name=str(payload.nvrName or "").strip(),
        vendor=normalized_vendor,
        host=str(payload.host or "").strip(),
        http_port=int(payload.httpPort or 0),
        sdk_port=int(payload.sdkPort or 0),
        username=payload.username,
        password=payload.password,
    )
    if not resolved_user or not resolved_pass:
        raise HTTPException(status_code=400, detail="No valid credentials to track the person.")

    discovery_only = bool(payload.discoveryOnly)
    reference_paths: list[Path] = []
    if not discovery_only:
        reference_paths = _collect_person_reference_paths(
            result_payload,
            selected_person_index=payload.selectedPersonIndex,
        )
        explicit_reference_paths = _collect_reference_paths_from_urls(
            job=job,
            urls=payload.referenceUrls,
        )
        for path in explicit_reference_paths:
            if path not in reference_paths:
                reference_paths.append(path)
    if not reference_paths and not discovery_only:
        raise HTTPException(
            status_code=400,
            detail="No confirmed person crops in this job. Confirm the associated person first.",
        )

    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found")
        job.status = "running"
        job.stage = "track_person_prepare"
        job.detail = "Preparing person tracking on the next camera..."
        job.progress = 0.82
        job.updated_at = _now_iso()

    def runner() -> None:
        runner_started = time.perf_counter()
        try:
            with ENGINE_LOCK:
                track_dir = job_dir / "related_person"
                downloads_dir = track_dir / "downloads"
                refs_dir = track_dir / "references"
                scans_dir = track_dir / "scans"
                deep_dir = track_dir / "deep"
                downloads_dir.mkdir(parents=True, exist_ok=True)
                refs_dir.mkdir(parents=True, exist_ok=True)
                scans_dir.mkdir(parents=True, exist_ok=True)
                deep_dir.mkdir(parents=True, exist_ok=True)

                copied_refs: list[dict[str, Any]] = []
                copied_ref_paths: list[Path] = []
                for idx, ref_path in enumerate(reference_paths, start=1):
                    copied = refs_dir / f"reference_{idx:02d}{ref_path.suffix.lower() or '.jpg'}"
                    copied.write_bytes(ref_path.read_bytes())
                    copied_refs.append({"index": idx - 1, "path": str(copied), "source_path": str(ref_path)})
                    copied_ref_paths.append(copied)

                def on_progress(stage: str, detail: str, ratio: float) -> None:
                    base = 0.82
                    span = 0.17
                    if stage in ("download", "server_download", "transfer", "normalize"):
                        base, span = 0.82, 0.06
                    elif stage in ("person_track_coarse", "person_track_refine"):
                        base, span = 0.88, 0.06
                    elif stage in ("deep", "deep_analysis", "person_track_deep"):
                        base, span = 0.94, 0.05
                    progress = base + (span * max(0.0, min(1.0, float(ratio))))
                    _update_job(job_id, stage=stage, detail=detail, progress=progress)

                _update_job(
                    job_id,
                    stage="server_download",
                    detail="Downloading the next camera clip to track the person...",
                    progress=0.83,
                )

                with _measure_job_phase(
                    job_id,
                    "track_source_download",
                    vendor=normalized_vendor,
                    channel=int(payload.logicalChannel),
                    requestedSeconds=round((end_dt - start_dt).total_seconds(), 2),
                ):
                    if normalized_vendor == "hikvision":
                        bridge = HikvisionBridgeSettings(
                            ssh_host=runtime_config.REMOTE_BRIDGE_HOST,
                            ssh_user=runtime_config.REMOTE_BRIDGE_USER,
                            ssh_key_path=runtime_config.SSH_KEY_PATH,
                            remote_python=runtime_config.REMOTE_BRIDGE_PYTHON,
                            local_download_dir=downloads_dir,
                        )
                        clip_result = download_clip_via_bridge(
                            bridge=bridge,
                            host=str(payload.host).strip(),
                            sdk_port=int(payload.sdkPort),
                            username=resolved_user,
                            password=resolved_pass,
                            logical_channel=int(payload.logicalChannel),
                            start_dt=start_dt,
                            end_dt=end_dt,
                            local_target_dir=downloads_dir,
                            normalize_for_review=False,
                            progress_callback=lambda s, d: on_progress(s, d, 0.6),
                        )
                    else:
                        bridge = DahuaRemoteBridgeSettings(
                            ssh_host=runtime_config.REMOTE_BRIDGE_HOST,
                            ssh_user=runtime_config.REMOTE_BRIDGE_USER,
                            ssh_key_path=runtime_config.SSH_KEY_PATH,
                            remote_python=runtime_config.REMOTE_BRIDGE_PYTHON,
                            remote_sdk_dir=runtime_config.DAHUA_REMOTE_SDK_DIR,
                        )
                        clip_result = _download_dahua_investigation_clip(
                            bridge=bridge,
                            host=str(payload.host).strip(),
                            sdk_port=int(payload.sdkPort),
                            username=resolved_user,
                            password=resolved_pass,
                            logical_channel=int(payload.logicalChannel),
                            start_dt=start_dt,
                            end_dt=end_dt,
                            local_target_dir=downloads_dir,
                            nvr_id=payload.nvrId,
                            nvr_name=str(payload.nvrName or "").strip(),
                            camera_id=str(payload.cameraId or "").strip(),
                            camera_name=str(payload.cameraName or "").strip(),
                            progress_callback=lambda s, d: on_progress(s, d, 0.6),
                        )

                secondary_clip_path = ensure_analysis_clip(
                    Path(clip_result["final_local_path"]),
                    output_dir=downloads_dir,
                )

                if discovery_only or not copied_ref_paths:
                    with _measure_job_phase(job_id, "track_coarse_scan", mode="discovery"):
                        coarse_report = _scan_clip_for_person_candidates(
                            video_path=secondary_clip_path,
                            output_dir=scans_dir / "coarse_person_discovery",
                            sample_every_seconds=max(0.35, float(payload.coarseStepSeconds or 2.0)),
                            stage_label="person_track_coarse",
                            keep_top=16,
                            time_offset_seconds=0.0,
                            on_progress=on_progress,
                        )
                else:
                    with _measure_job_phase(job_id, "track_coarse_scan", mode="reference", references=len(copied_ref_paths)):
                        coarse_report = _scan_clip_for_person_references(
                            reference_paths=copied_ref_paths,
                            video_path=secondary_clip_path,
                            output_dir=scans_dir / "coarse_person",
                            sample_every_seconds=float(payload.coarseStepSeconds or 2.0),
                            similarity_threshold=max(0.28, float(payload.similarityThreshold or 0.45) - 0.08),
                            stage_label="person_track_coarse",
                            keep_top=12,
                            time_offset_seconds=0.0,
                            on_progress=on_progress,
                        )
                coarse_candidates = coarse_report.get("top_hits") or []
                if not isinstance(coarse_candidates, list) or not coarse_candidates:
                    raise RuntimeError(
                        "No usable people found on the selected camera for this range."
                        if discovery_only
                        else "I did not find the person in the selected range."
                    )

                best_coarse = coarse_candidates[0]
                secondary_duration = 0.0
                capture = cv2.VideoCapture(str(secondary_clip_path))
                if capture.isOpened():
                    fps = capture.get(cv2.CAP_PROP_FPS) or 1.0
                    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                    secondary_duration = total_frames / fps if fps else 0.0
                capture.release()

                refine_radius = max(float(payload.coarseStepSeconds or 2.0) * 2.0, 3.0)
                refine_start = max(0.0, float(best_coarse.get("absolute_seconds", 0.0)) - refine_radius)
                refine_end = (
                    min(secondary_duration, float(best_coarse.get("absolute_seconds", 0.0)) + refine_radius)
                    if secondary_duration > 0
                    else float(best_coarse.get("absolute_seconds", 0.0)) + refine_radius
                )
                if refine_end <= refine_start:
                    refine_end = refine_start + max(5.0, refine_radius)

                with _measure_job_phase(
                    job_id,
                    "track_refine_segment_extract",
                    requestedSeconds=round(refine_end - refine_start, 2),
                ):
                    refine_segment_path = extract_video_segment(
                        source_video=secondary_clip_path,
                        output_video=scans_dir / "refine_segment.mp4",
                        start_seconds=refine_start,
                        end_seconds=refine_end,
                    )

                if discovery_only or not copied_ref_paths:
                    with _measure_job_phase(job_id, "track_refine_scan", mode="discovery"):
                        refine_report = _scan_clip_for_person_candidates(
                            video_path=refine_segment_path,
                            output_dir=scans_dir / "refine_person_discovery",
                            sample_every_seconds=max(0.25, float(payload.refineStepSeconds or 1.0)),
                            stage_label="person_track_refine",
                            keep_top=16,
                            time_offset_seconds=refine_start,
                            on_progress=on_progress,
                        )
                else:
                    with _measure_job_phase(job_id, "track_refine_scan", mode="reference", references=len(copied_ref_paths)):
                        refine_report = _scan_clip_for_person_references(
                            reference_paths=copied_ref_paths,
                            video_path=refine_segment_path,
                            output_dir=scans_dir / "refine_person",
                            sample_every_seconds=max(0.35, float(payload.refineStepSeconds or 1.0)),
                            similarity_threshold=max(0.25, float(payload.similarityThreshold or 0.45) - 0.10),
                            stage_label="person_track_refine",
                            keep_top=12,
                            time_offset_seconds=refine_start,
                            on_progress=on_progress,
                        )

                refined_first = (
                    refine_report.get("earliest_hit")
                    or best_coarse
                )

                deep_radius = float(payload.investigationRadius or 20.0)
                deep_start = max(0.0, float(refined_first.get("absolute_seconds", 0.0)) - deep_radius)
                deep_end = (
                    min(secondary_duration, float(refined_first.get("absolute_seconds", 0.0)) + deep_radius)
                    if secondary_duration > 0
                    else float(refined_first.get("absolute_seconds", 0.0)) + deep_radius
                )
                if deep_end <= deep_start:
                    deep_end = deep_start + max(5.0, deep_radius)

                with _measure_job_phase(
                    job_id,
                    "track_deep_segment_extract",
                    requestedSeconds=round(deep_end - deep_start, 2),
                ):
                    deep_segment_path = extract_video_segment(
                        source_video=secondary_clip_path,
                        output_video=deep_dir / "deep_segment.mp4",
                        start_seconds=deep_start,
                        end_seconds=deep_end,
                    )

                if discovery_only or not copied_ref_paths:
                    with _measure_job_phase(job_id, "track_deep_scan", mode="discovery"):
                        deep_report = _scan_clip_for_person_candidates(
                            video_path=deep_segment_path,
                            output_dir=deep_dir / "person_analysis_discovery",
                            sample_every_seconds=0.25,
                            stage_label="person_track_deep",
                            keep_top=20,
                            time_offset_seconds=deep_start,
                            on_progress=on_progress,
                        )
                else:
                    with _measure_job_phase(job_id, "track_deep_scan", mode="reference", references=len(copied_ref_paths)):
                        deep_report = _scan_clip_for_person_references(
                            reference_paths=copied_ref_paths,
                            video_path=deep_segment_path,
                            output_dir=deep_dir / "person_analysis",
                            sample_every_seconds=0.35,
                            similarity_threshold=max(0.24, float(payload.similarityThreshold or 0.45) - 0.12),
                            stage_label="person_track_deep",
                            keep_top=16,
                            time_offset_seconds=deep_start,
                            on_progress=on_progress,
                        )
                deep_report["matches"] = deep_report.get("top_hits") or []
                deep_first = (
                    deep_report.get("earliest_hit")
                    or refine_report.get("earliest_hit")
                    or refined_first
                )
                best_reference_path = None
                if copied_ref_paths:
                    best_reference_path = Path(
                        str(
                            (deep_first or best_coarse).get("reference_path")
                            or best_coarse.get("reference_path")
                            or copied_ref_paths[0]
                        )
                    )

                track_payload = {
                    "camera_name": str(payload.logicalChannel),
                    "mode": "person_track",
                    "clip": {
                        "path": str(secondary_clip_path),
                        "duration_seconds": round(float(secondary_duration), 2),
                        "start_dt": start_dt.isoformat(),
                        "end_dt": end_dt.isoformat(),
                    },
                    "tracking_clip": {
                        "path": str(deep_segment_path),
                        "start_seconds": round(float(deep_start), 2),
                        "end_seconds": round(float(deep_end), 2),
                    },
                    "references": copied_refs,
                    "discovery_only": discovery_only,
                    "selected_reference_index": int(best_coarse.get("reference_index", 0) or 0),
                    "selected_reference_path": str(best_reference_path) if best_reference_path else "",
                    "coarse_report": coarse_report,
                    "refine_report": refine_report,
                    "refined_first": refined_first,
                    "deep": deep_report,
                    "first_match": deep_first or refined_first,
                    "next_step": "tracking_review",
                }

                next_payload = dict(result_payload)
                next_payload["person_track"] = track_payload
                next_payload = _rewrite_paths_to_urls(job, next_payload)
                _record_job_metric(
                    job_id,
                    "track_person_total",
                    time.perf_counter() - runner_started,
                    status="done",
                    candidates=len(deep_report.get("matches") or []),
                )

                with JOBS_LOCK:
                    job2 = JOBS.get(job_id)
                    if not job2:
                        return
                    job2.status = "done"
                    job2.stage = "done"
                    job2.detail = "Rastreo de persona completado."
                    job2.progress = 1.0
                    job2.result = next_payload
                    job2.updated_at = _now_iso()
                    _persist_job_state(job2)
        except Exception as exc:
            _record_job_metric(
                job_id,
                "track_person_total",
                time.perf_counter() - runner_started,
                status="error",
            )
            with JOBS_LOCK:
                job2 = JOBS.get(job_id)
                if job2:
                    job2.status = "error"
                    job2.stage = "error"
                    job2.detail = "Person tracking failed."
                    job2.error = str(exc)
                    job2.progress = min(float(job2.progress or 0.0), 0.99)
                    job2.updated_at = _now_iso()
                    _persist_job_state(job2)

    background.add_task(runner)
    return {"jobId": job_id}
