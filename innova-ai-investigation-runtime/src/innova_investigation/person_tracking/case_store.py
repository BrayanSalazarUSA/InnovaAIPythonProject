"""Persistencia del caso de rastreo entre camaras.

Por que hace falta
------------------
Un job cubre UNA camara y un rango. Pero rastrear a alguien del chute hasta su
casa son varias camaras seguidas, y entre ellas tienen que sobrevivir dos cosas:

* la **galeria**: los recortes que el investigador fue confirmando. Es lo que
  convierte una foto de referencia en quince recortes reales de estas camaras
  con esta luz, y es la mejora de precision mas grande del modo;
* la **ruta**: los tramos confirmados en orden, que es el entregable de la
  investigacion.

Se resuelve con un archivo JSON en la carpeta del job raiz. Sin base de datos y
sin estado en memoria: si el runtime se reinicia a mitad de una investigacion,
el caso sigue ahi.

Modelo
------
El ``caseId`` es el id del primer job. Cada job siguiente (una camara mas) es un
"leg" que apunta al mismo caso. Los recortes NO se copian: se guardan las rutas
a los que ya escribio cada job, que viven bajo su propia carpeta de evidencia.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


CASE_FILE_NAME = "case.json"

# Un lock por proceso alcanza: el runtime es de un solo proceso y las escrituras
# son cortas. Evita que dos confirmaciones seguidas se pisen.
_CASE_LOCK = threading.Lock()


@dataclass(slots=True)
class CaseLeg:
    """Una camara analizada dentro del caso."""

    job_id: str
    camera_id: str = ""
    camera_name: str = ""
    logical_channel: int = 0
    start_dt: str = ""
    end_dt: str = ""
    created_at: str = ""

    def to_payload(self) -> dict[str, Any]:
        return {
            "jobId": self.job_id,
            "cameraId": self.camera_id,
            "cameraName": self.camera_name,
            "logicalChannel": int(self.logical_channel or 0),
            "startDt": self.start_dt,
            "endDt": self.end_dt,
            "createdAt": self.created_at,
        }


@dataclass(slots=True)
class ConfirmedSighting:
    """Un tramo que el investigador marco como el sujeto."""

    job_id: str
    segment_id: str
    camera_id: str = ""
    camera_name: str = ""
    logical_channel: int = 0
    start_dt: str = ""
    end_dt: str = ""
    score: float = 0.0
    crop_path: str = ""
    frame_path: str = ""
    clip_path: str = ""
    confirmed_at: str = ""

    def to_payload(self) -> dict[str, Any]:
        return {
            "jobId": self.job_id,
            "segmentId": self.segment_id,
            "cameraId": self.camera_id,
            "cameraName": self.camera_name,
            "logicalChannel": int(self.logical_channel or 0),
            "startDt": self.start_dt,
            "endDt": self.end_dt,
            "score": round(float(self.score), 4),
            "confirmedAt": self.confirmed_at,
        }


@dataclass
class CaseState:
    case_id: str
    root_job_id: str
    created_at: str = ""
    updated_at: str = ""
    legs: list[CaseLeg] = field(default_factory=list)
    confirmed: list[ConfirmedSighting] = field(default_factory=list)
    positives: list[str] = field(default_factory=list)
    negatives: list[str] = field(default_factory=list)
    match_threshold: float = 0.55
    gate_distance: float = 34.0
    reference_path: str = ""

    # -- consultas ---------------------------------------------------------

    @property
    def last_sighting(self) -> ConfirmedSighting | None:
        """El avistamiento confirmado mas reciente en el tiempo.

        Es el punto de partida para elegir la ventana de la siguiente camara.
        Se ordena por hora del avistamiento, no por orden de confirmacion: el
        investigador puede confirmar hacia atras en el tiempo.
        """
        if not self.confirmed:
            return None
        return max(self.confirmed, key=lambda item: str(item.end_dt or item.start_dt))

    @property
    def first_sighting(self) -> ConfirmedSighting | None:
        if not self.confirmed:
            return None
        return min(self.confirmed, key=lambda item: str(item.start_dt or item.end_dt))

    def timeline(self) -> list[dict[str, Any]]:
        """La ruta reconstruida, en orden cronologico."""
        return [
            item.to_payload()
            for item in sorted(self.confirmed, key=lambda i: str(i.start_dt or i.end_dt))
        ]

    def to_payload(self) -> dict[str, Any]:
        return {
            "caseId": self.case_id,
            "rootJobId": self.root_job_id,
            "createdAt": self.created_at,
            "updatedAt": self.updated_at,
            "legs": [leg.to_payload() for leg in self.legs],
            "timeline": self.timeline(),
            "gallery": {
                "positives": len(self.positives),
                "negatives": len(self.negatives),
                "matchThreshold": round(float(self.match_threshold), 4),
                "gateDistance": round(float(self.gate_distance), 2),
            },
            "confirmedCount": len(self.confirmed),
        }

    def to_disk(self) -> dict[str, Any]:
        """Igual que to_payload pero con las rutas, que no salen al navegador."""
        payload = self.to_payload()
        payload["positives"] = list(self.positives)
        payload["negatives"] = list(self.negatives)
        payload["referencePath"] = self.reference_path
        payload["confirmed"] = [
            {
                **item.to_payload(),
                "cropPath": item.crop_path,
                "framePath": item.frame_path,
                "clipPath": item.clip_path,
            }
            for item in self.confirmed
        ]
        return payload


# --------------------------------------------------------------------------
# Lectura y escritura
# --------------------------------------------------------------------------

def case_file(root_job_dir: Path) -> Path:
    return root_job_dir / "person_tracking" / CASE_FILE_NAME


def load_case(root_job_dir: Path) -> CaseState | None:
    path = case_file(root_job_dir)
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None

    state = CaseState(
        case_id=str(raw.get("caseId") or ""),
        root_job_id=str(raw.get("rootJobId") or ""),
        created_at=str(raw.get("createdAt") or ""),
        updated_at=str(raw.get("updatedAt") or ""),
        positives=[str(p) for p in (raw.get("positives") or [])],
        negatives=[str(p) for p in (raw.get("negatives") or [])],
        match_threshold=float(raw.get("gallery", {}).get("matchThreshold", 0.55) or 0.55),
        gate_distance=float(raw.get("gallery", {}).get("gateDistance", 34.0) or 34.0),
        reference_path=str(raw.get("referencePath") or ""),
    )
    for leg in raw.get("legs") or []:
        if not isinstance(leg, dict):
            continue
        state.legs.append(
            CaseLeg(
                job_id=str(leg.get("jobId") or ""),
                camera_id=str(leg.get("cameraId") or ""),
                camera_name=str(leg.get("cameraName") or ""),
                logical_channel=int(leg.get("logicalChannel") or 0),
                start_dt=str(leg.get("startDt") or ""),
                end_dt=str(leg.get("endDt") or ""),
                created_at=str(leg.get("createdAt") or ""),
            )
        )
    for item in raw.get("confirmed") or []:
        if not isinstance(item, dict):
            continue
        state.confirmed.append(
            ConfirmedSighting(
                job_id=str(item.get("jobId") or ""),
                segment_id=str(item.get("segmentId") or ""),
                camera_id=str(item.get("cameraId") or ""),
                camera_name=str(item.get("cameraName") or ""),
                logical_channel=int(item.get("logicalChannel") or 0),
                start_dt=str(item.get("startDt") or ""),
                end_dt=str(item.get("endDt") or ""),
                score=float(item.get("score") or 0.0),
                crop_path=str(item.get("cropPath") or ""),
                frame_path=str(item.get("framePath") or ""),
                clip_path=str(item.get("clipPath") or ""),
                confirmed_at=str(item.get("confirmedAt") or ""),
            )
        )
    return state


def save_case(root_job_dir: Path, state: CaseState, *, now: str) -> None:
    state.updated_at = now
    path = case_file(root_job_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state.to_disk(), indent=2, ensure_ascii=False), encoding="utf-8")
    # Escritura atomica: si el runtime se cae a mitad, el case.json anterior
    # sigue siendo valido en vez de quedar truncado.
    tmp.replace(path)


def create_case(
    *,
    root_job_dir: Path,
    root_job_id: str,
    reference_path: str,
    match_threshold: float,
    gate_distance: float,
    leg: CaseLeg,
    now: str,
    positive_paths: list[str] | None = None,
) -> CaseState:
    # La primera camara puede arrancar con una foto y hasta tres vistas extra.
    # Todas deben sobrevivir al salto de camara: guardar solo ``reference_path``
    # hacia que el caso perdiera las fotos adicionales al crear el siguiente job.
    positives: list[str] = []
    for path in [reference_path, *(positive_paths or [])]:
        normalized = str(path or "").strip()
        if normalized and normalized not in positives:
            positives.append(normalized)
    state = CaseState(
        case_id=root_job_id,
        root_job_id=root_job_id,
        created_at=now,
        updated_at=now,
        legs=[leg],
        positives=positives,
        match_threshold=match_threshold,
        gate_distance=gate_distance,
        reference_path=reference_path,
    )
    with _CASE_LOCK:
        save_case(root_job_dir, state, now=now)
    return state


def update_case(root_job_dir: Path, mutate: Any, *, now: str) -> CaseState | None:
    """Lee, aplica ``mutate(state)`` y guarda, todo bajo el mismo lock.

    Leer y escribir por separado deja una ventana en la que dos confirmaciones
    seguidas se pisan y una se pierde.
    """
    with _CASE_LOCK:
        state = load_case(root_job_dir)
        if state is None:
            return None
        mutate(state)
        save_case(root_job_dir, state, now=now)
        return state
