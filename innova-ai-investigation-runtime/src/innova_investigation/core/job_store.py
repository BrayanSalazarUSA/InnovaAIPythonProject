from __future__ import annotations

import json
import shutil
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator


@dataclass(slots=True)
class JobState:
    """Runtime state for one asynchronous investigation job.

    This is intentionally small and serializable so API controllers can persist
    progress snapshots without knowing implementation details of each engine.
    """

    job_id: str
    created_at: str
    updated_at: str
    status: str = "running"  # running|done|completed_with_warnings|error|cancelled
    stage: str = "prepare"
    detail: str = "Iniciando..."
    progress: float = 0.0
    error: str = ""
    result: dict[str, Any] | None = None
    partial_result: dict[str, Any] | None = None
    cancel_requested: bool = False
    # Detalle estructurado de una falla: que sonda, que hora se pidio, que
    # respondio el equipo y cuantos intentos se hicieron. Sin esto la UI solo
    # puede decir "fallo" y el operador queda ciego.
    failure: dict[str, Any] | None = None
    base_url: str = ""
    job_dir: Path = field(default_factory=Path)
    performance: dict[str, Any] = field(default_factory=dict)
    # Solo los jobs creados despues de introducir la politica de retencion se
    # pueden borrar automaticamente. Los directorios historicos quedan intactos
    # para que el operador los revise y retire manualmente.
    retention_eligible: bool = True

    def to_payload(self) -> dict[str, Any]:
        payload = {
            "jobId": self.job_id,
            "status": self.status,
            "stage": self.stage,
            "detail": self.detail,
            "progress": round(float(self.progress), 4),
            "createdAt": self.created_at,
            "updatedAt": self.updated_at,
        }
        if self.status == "error":
            payload["error"] = self.error or "Job failed"
            if self.failure:
                payload["failure"] = self.failure
            # Una corrida fallida conserva lo que alcanzo a analizar. Antes se
            # perdia: el operador veia el error sin las sondas ya descargadas.
            if self.partial_result is not None:
                payload["partialResult"] = self.partial_result
        if self.status == "cancelled":
            payload["cancelled"] = True
        if self.status == "running" and self.partial_result is not None:
            payload["partialResult"] = self.partial_result
        if self.status in ("done", "completed_with_warnings") and self.result is not None:
            payload["result"] = self.result
        if self.status == "completed_with_warnings":
            payload["completedWithWarnings"] = True
        if self.performance:
            payload["performance"] = self.performance
        return payload

    def to_persisted_payload(self) -> dict[str, Any]:
        """Estado publico mas metadatos privados necesarios para recuperarlo.

        ``to_payload`` sigue siendo el contrato del navegador. Este segundo
        formato guarda solo datos operativos (nunca credenciales) para que un
        reinicio pueda reconstruir URLs, cancelacion y politica de retencion.
        """
        payload = self.to_payload()
        payload["_runtime"] = {
            "baseUrl": self.base_url,
            "jobDir": str(self.job_dir),
            "cancelRequested": bool(self.cancel_requested),
            "retentionEligible": bool(self.retention_eligible),
        }
        # Mientras corre ya sale en el payload publico. Se conserva tambien aqui
        # para compatibilidad si aparece un estado terminal no contemplado.
        if self.partial_result is not None:
            payload["_runtime"]["partialResult"] = self.partial_result
        return payload


JOBS: dict[str, JobState] = {}
JOBS_LOCK = threading.Lock()


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def persist_job_state(job: JobState) -> None:
    if not job.job_dir:
        return
    try:
        job.job_dir.mkdir(parents=True, exist_ok=True)
        state_path = job.job_dir / "job_state.json"
        tmp_path = job.job_dir / "job_state.json.tmp"
        with tmp_path.open("w", encoding="utf-8") as file:
            json.dump(job.to_persisted_payload(), file, indent=2, ensure_ascii=False)
        tmp_path.replace(state_path)
        if job.performance:
            with (job.job_dir / "performance.json").open("w", encoding="utf-8") as file:
                json.dump(job.performance, file, indent=2, ensure_ascii=False)
    except Exception:
        # Job persistence is best-effort; the in-memory state remains canonical
        # while the server process is alive.
        pass


def _parse_persisted_time(value: Any) -> datetime | None:
    raw = str(value or "").strip()
    if not raw:
        return None
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except Exception:
        return None


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def restore_job_from_directory(job_dir: Path, *, mark_interrupted: bool = True) -> JobState | None:
    """Reconstruye un job persistido sin confiar en rutas del JSON.

    Un proceso en memoria no puede reanudar de forma segura una tarea que estaba
    ejecutandose cuando el runtime cayo. En ese caso se conserva el resultado
    parcial y se marca como error recuperable en vez de dejarlo eternamente en
    ``running``.
    """
    state_path = Path(job_dir) / "job_state.json"
    if not state_path.exists():
        return None
    try:
        raw = json.loads(state_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(raw, dict):
        return None

    runtime = raw.get("_runtime") if isinstance(raw.get("_runtime"), dict) else {}
    job_id = str(raw.get("jobId") or Path(job_dir).name).strip()
    if not job_id:
        return None

    status = str(raw.get("status") or "error").strip().lower()
    interrupted = mark_interrupted and status in {"running", "cancelling"}
    failure = raw.get("failure") if isinstance(raw.get("failure"), dict) else None
    error = str(raw.get("error") or "")
    detail = str(raw.get("detail") or "")
    if interrupted:
        status = "error"
        error = "The runtime restarted before this job finished. Retry the incomplete search."
        detail = error
        failure = {
            "kind": "runtime_restart",
            "recoverable": True,
            "message": error,
        }
    restored_updated_at = now_iso() if interrupted else str(raw.get("updatedAt") or now_iso())

    partial_result = raw.get("partialResult")
    if partial_result is None:
        partial_result = runtime.get("partialResult")

    job = JobState(
        job_id=job_id,
        created_at=str(raw.get("createdAt") or now_iso()),
        updated_at=restored_updated_at,
        status=status,
        stage="interrupted" if interrupted else str(raw.get("stage") or "recovered"),
        detail=detail or "Recovered from disk.",
        progress=_safe_float(raw.get("progress"), 0.0),
        error=error,
        result=raw.get("result") if isinstance(raw.get("result"), dict) else None,
        partial_result=partial_result if isinstance(partial_result, dict) else None,
        cancel_requested=bool(runtime.get("cancelRequested", False)),
        failure=failure,
        base_url=str(runtime.get("baseUrl") or "").rstrip("/"),
        job_dir=Path(job_dir),
        performance=raw.get("performance") if isinstance(raw.get("performance"), dict) else {},
        # Los jobs viejos no traen esta marca y nunca se eliminan por sorpresa.
        retention_eligible=bool(runtime.get("retentionEligible", False)),
    )

    with JOBS_LOCK:
        JOBS[job_id] = job
    if interrupted:
        persist_job_state(job)
    return job


def restore_jobs(output_root: Path) -> dict[str, int]:
    """Carga todos los jobs validos que sobreviven en ``output/api_jobs``."""
    root = Path(output_root)
    stats = {"restored": 0, "interrupted": 0, "invalid": 0}
    if not root.exists():
        return stats
    for job_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        with JOBS_LOCK:
            if job_dir.name in JOBS:
                continue
        job = restore_job_from_directory(job_dir)
        if job is None:
            stats["invalid"] += 1
            continue
        stats["restored"] += 1
        if job.failure and job.failure.get("kind") == "runtime_restart":
            stats["interrupted"] += 1
    return stats


def cleanup_expired_jobs(
    output_root: Path,
    *,
    retention_days: int,
    now: datetime | None = None,
) -> dict[str, int]:
    """Elimina solo jobs nuevos, terminales y marcados para retencion.

    Los jobs historicos carecen de ``retentionEligible`` y quedan fuera. Asi la
    politica puede activarse para el futuro sin borrar el archivo existente que
    el usuario esta depurando manualmente.
    """
    stats = {"deleted": 0, "kept": 0, "invalid": 0}
    if retention_days <= 0:
        return stats
    root = Path(output_root)
    if not root.exists():
        return stats
    cutoff = (now or datetime.now(timezone.utc)) - timedelta(days=retention_days)
    terminal = {"done", "completed_with_warnings", "error", "cancelled"}

    for job_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        state_path = job_dir / "job_state.json"
        try:
            raw = json.loads(state_path.read_text(encoding="utf-8"))
        except Exception:
            stats["invalid"] += 1
            continue
        runtime = raw.get("_runtime") if isinstance(raw.get("_runtime"), dict) else {}
        if not bool(runtime.get("retentionEligible", False)):
            stats["kept"] += 1
            continue
        if str(raw.get("status") or "").lower() not in terminal:
            stats["kept"] += 1
            continue
        updated_at = _parse_persisted_time(raw.get("updatedAt"))
        if updated_at is None or updated_at >= cutoff:
            stats["kept"] += 1
            continue

        job_id = str(raw.get("jobId") or job_dir.name)
        shutil.rmtree(job_dir)
        with JOBS_LOCK:
            JOBS.pop(job_id, None)
        stats["deleted"] += 1
    return stats


def record_job_metric(job_id: str, phase: str, elapsed_seconds: float, **metadata: Any) -> None:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
        phases = job.performance.setdefault("phases", {})
        current = phases.setdefault(
            phase,
            {
                "count": 0,
                "totalSeconds": 0.0,
                "lastSeconds": 0.0,
                "maxSeconds": 0.0,
                "samples": [],
            },
        )
        elapsed = round(max(0.0, float(elapsed_seconds)), 3)
        current["count"] = int(current.get("count", 0) or 0) + 1
        current["totalSeconds"] = round(float(current.get("totalSeconds", 0.0) or 0.0) + elapsed, 3)
        current["lastSeconds"] = elapsed
        current["maxSeconds"] = round(max(float(current.get("maxSeconds", 0.0) or 0.0), elapsed), 3)
        if metadata:
            samples = current.setdefault("samples", [])
            samples.append({"seconds": elapsed, **metadata})
            current["samples"] = samples[-30:]
        job.performance["updatedAt"] = now_iso()
        job.updated_at = job.performance["updatedAt"]
        persist_job_state(job)


@contextmanager
def measure_job_phase(job_id: str, phase: str, **metadata: Any) -> Iterator[None]:
    started = time.perf_counter()
    try:
        yield
    finally:
        record_job_metric(job_id, phase, time.perf_counter() - started, **metadata)


def update_job(job_id: str, *, stage: str | None = None, detail: str | None = None, progress: float | None = None) -> None:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
        if stage is not None:
            job.stage = stage
        if detail is not None:
            job.detail = detail
        if progress is not None:
            job.progress = max(0.0, min(1.0, float(progress)))
        job.updated_at = now_iso()
        persist_job_state(job)


def update_job_partial(job_id: str, partial_result: dict[str, Any]) -> None:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            return
        job.partial_result = partial_result
        job.updated_at = now_iso()
        persist_job_state(job)


def job_cancel_requested(job_id: str) -> bool:
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        return bool(job and job.cancel_requested)
