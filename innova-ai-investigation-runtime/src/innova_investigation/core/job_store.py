from __future__ import annotations

import json
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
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
    status: str = "running"  # running|done|error|cancelled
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
        if self.status == "done" and self.result is not None:
            payload["result"] = self.result
        if self.performance:
            payload["performance"] = self.performance
        return payload


JOBS: dict[str, JobState] = {}
JOBS_LOCK = threading.Lock()


def now_iso() -> str:
    return datetime.utcnow().isoformat() + "Z"


def persist_job_state(job: JobState) -> None:
    if not job.job_dir:
        return
    try:
        job.job_dir.mkdir(parents=True, exist_ok=True)
        with (job.job_dir / "job_state.json").open("w", encoding="utf-8") as file:
            json.dump(job.to_payload(), file, indent=2, ensure_ascii=False)
        if job.performance:
            with (job.job_dir / "performance.json").open("w", encoding="utf-8") as file:
                json.dump(job.performance, file, indent=2, ensure_ascii=False)
    except Exception:
        # Job persistence is best-effort; the in-memory state remains canonical
        # while the server process is alive.
        pass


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

