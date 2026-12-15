from __future__ import annotations

import json
import os
import shutil
import socket
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from .. import config as runtime_config
from ..core.job_store import now_iso


router = APIRouter(prefix="/api", tags=["health"])


@router.get("/health")
def health() -> dict[str, Any]:
    """Compatibilidad: liveness barato, sin llamadas de red ni disco pesado."""
    return liveness()


@router.get("/health/live")
def liveness() -> dict[str, Any]:
    return {
        "ok": True,
        "status": "alive",
        "service": "investigation-mvp",
        "time": now_iso(),
    }


def _backend_check() -> dict[str, Any]:
    base_url = str(runtime_config.BACKEND_API_BASE_URL or "").rstrip("/")
    if not base_url:
        return {"ok": False, "critical": True, "detail": "Backend URL is not configured."}
    readiness_url = base_url + "/health/ready"
    try:
        request = Request(readiness_url, method="GET", headers={"User-Agent": "InnovaReadiness/1.0"})
        with urlopen(request, timeout=2.5) as response:
            raw = response.read().decode("utf-8", errors="replace")
            payload = json.loads(raw) if raw else {}
            ready = bool(payload.get("ok")) if isinstance(payload, dict) else False
            return {
                "ok": ready,
                "critical": True,
                "detail": (
                    "Backend, database and S3 are ready."
                    if ready
                    else "Backend answered but reported degraded dependencies."
                ),
                "url": readiness_url,
                "checks": payload.get("checks", {}) if isinstance(payload, dict) else {},
            }
    except HTTPError as exc:
        try:
            payload = json.loads(exc.read().decode("utf-8", errors="replace"))
        except Exception:
            payload = {}
        return {
            "ok": False,
            "critical": True,
            "detail": f"Backend readiness failed (HTTP {exc.code}).",
            "url": readiness_url,
            "checks": payload.get("checks", {}) if isinstance(payload, dict) else {},
        }
    except (URLError, TimeoutError, OSError) as exc:
        return {
            "ok": False,
            "critical": True,
            "detail": f"Backend unavailable: {exc}",
            "url": readiness_url,
        }


def _output_check() -> tuple[dict[str, Any], dict[str, Any]]:
    output_dir = runtime_config.OUTPUT_DIR
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        writable = os.access(output_dir, os.W_OK)
        usage = shutil.disk_usage(output_dir)
        free_gb = usage.free / (1024 ** 3)
    except OSError as exc:
        failure = {"ok": False, "critical": True, "detail": f"Output directory unavailable: {exc}"}
        return failure, {"ok": False, "critical": True, "detail": failure["detail"]}
    output = {
        "ok": writable,
        "critical": True,
        "detail": "Output directory is writable." if writable else "Output directory is not writable.",
        "path": str(output_dir),
    }
    disk_ok = free_gb >= runtime_config.MIN_FREE_DISK_GB
    disk = {
        "ok": disk_ok,
        "critical": True,
        "detail": (
            f"{free_gb:.2f} GB free."
            if disk_ok
            else f"Only {free_gb:.2f} GB free; minimum is {runtime_config.MIN_FREE_DISK_GB:.2f} GB."
        ),
        "freeGb": round(free_gb, 2),
        "minimumGb": round(runtime_config.MIN_FREE_DISK_GB, 2),
    }
    return output, disk


def _model_check() -> dict[str, Any]:
    model_path = runtime_config.YOLO_MODEL_PATH
    if not model_path.is_file() or not os.access(model_path, os.R_OK):
        return {
            "ok": False,
            "critical": True,
            "detail": f"YOLO model is missing or unreadable: {model_path}",
        }
    try:
        # La primera llamada carga y valida realmente el modelo; despues queda
        # cacheado por el servicio de deteccion y este check es barato.
        from ..services.person_detection_service import _get_person_detector

        detector = _get_person_detector()
        return {
            "ok": detector is not None,
            "critical": True,
            "detail": f"YOLO model loaded from {model_path}.",
        }
    except Exception as exc:
        return {
            "ok": False,
            "critical": True,
            "detail": f"YOLO model could not be loaded: {type(exc).__name__}",
        }


def _remote_bridge_check() -> dict[str, Any]:
    remote_host = str(runtime_config.REMOTE_BRIDGE_HOST or "").strip()
    ssh_key = runtime_config.SSH_KEY_PATH
    if not remote_host or not ssh_key.exists():
        return {
            "ok": False,
            "critical": False,
            "detail": "Remote bridge host or SSH key is missing; local SDK modes may still work.",
        }
    try:
        with socket.create_connection((remote_host, 22), timeout=1.5):
            pass
        return {
            "ok": True,
            "critical": False,
            "detail": f"Remote bridge SSH port is reachable on {remote_host}.",
        }
    except OSError as exc:
        return {
            "ok": False,
            "critical": False,
            "detail": f"Remote bridge is configured but unreachable: {exc}",
        }


def dependency_checks() -> dict[str, dict[str, Any]]:
    output, disk = _output_check()
    ffmpeg_path = shutil.which("ffmpeg")

    return {
        "output": output,
        "disk": disk,
        "ffmpeg": {
            "ok": bool(ffmpeg_path),
            "critical": True,
            "detail": f"ffmpeg found at {ffmpeg_path}." if ffmpeg_path else "ffmpeg is not available in PATH.",
        },
        "yoloModel": _model_check(),
        "backend": _backend_check(),
        # Un servidor que solo use SDK local puede operar sin SSH remoto.
        "remoteBridge": _remote_bridge_check(),
    }


@router.get("/health/dependencies")
def dependencies() -> dict[str, Any]:
    checks = dependency_checks()
    return {
        "ok": all(item.get("ok") for item in checks.values() if item.get("critical")),
        "status": "ready" if all(item.get("ok") for item in checks.values() if item.get("critical")) else "degraded",
        "service": "investigation-mvp",
        "time": now_iso(),
        "checks": checks,
    }


@router.get("/health/ready")
def readiness() -> JSONResponse:
    payload = dependencies()
    return JSONResponse(status_code=200 if payload["ok"] else 503, content=payload)
