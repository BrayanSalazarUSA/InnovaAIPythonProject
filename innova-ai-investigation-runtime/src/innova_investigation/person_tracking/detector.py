"""Deteccion de personas por lotes.

Reutiliza el MISMO modelo YOLO que ya carga el runtime
(``services/person_detection_service._get_person_detector``), para no tener dos
copias del modelo en memoria.

La diferencia con el detector actual es que aqui se le pasa una lista de frames
a ``predict``. Ultralytics batchea internamente: menos overhead de preproceso y
de transferencia, y en GPU/MPS la diferencia es grande. En CPU tipicamente 2-4x.
"""

from __future__ import annotations

import os
from typing import Any, Sequence

import numpy as np

from .. import config as runtime_config
from ..services.person_detection_service import _get_person_detector


PERSON_CLASS_ID = 0


def _resolve_device() -> str:
    """Device de YOLO para ESTE modo.

    Deliberadamente separado de ``PERSON_DETECTION_DEVICE``, que comparten el
    modo objeto, el ROI interaction search y el event monitor. Asi se puede
    poner ``INNOVA_PERSON_TRACKING_DEVICE=mps`` en el .env para acelerar el
    rastreo de personas en el Mac sin cambiarle el device a los modos que ya
    estan funcionando y validados en CPU.

    Sin la variable, se usa el device global de siempre.
    """
    own = str(os.getenv("INNOVA_PERSON_TRACKING_DEVICE", "") or "").strip()
    if own:
        return own
    return str(getattr(runtime_config, "PERSON_DETECTION_DEVICE", "cpu"))


def detect_people_batch(
    frames: Sequence[np.ndarray],
    *,
    confidence: float | None = None,
    imgsz: int | None = None,
) -> list[list[dict[str, Any]]]:
    """Detecta personas en varios frames de una sola llamada.

    Devuelve una lista paralela a ``frames``; cada elemento es la lista de
    detecciones de ese frame con el mismo formato que usa el resto del runtime:
    ``{"bbox": [x1, y1, x2, y2], "confidence": float}``.
    """
    if not frames:
        return []

    detector = _get_person_detector()
    conf = float(
        confidence
        if confidence is not None
        else getattr(runtime_config, "PERSON_CONFIDENCE_THRESHOLD", 0.35)
    )
    predict_kwargs: dict[str, Any] = {
        "classes": [PERSON_CLASS_ID],
        "conf": conf,
        "device": _resolve_device(),
        "verbose": False,
    }
    if imgsz:
        predict_kwargs["imgsz"] = int(imgsz)

    results = detector.predict(list(frames), **predict_kwargs)

    output: list[list[dict[str, Any]]] = []
    for frame, result in zip(frames, results, strict=False):
        height, width = frame.shape[:2]
        detections: list[dict[str, Any]] = []
        boxes = getattr(result, "boxes", None)
        if boxes is not None:
            for box in boxes:
                xyxy = box.xyxy[0].detach().cpu().numpy().astype(int).tolist()
                x1, y1, x2, y2 = xyxy[:4]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(width, x2), min(height, y2)
                if x2 <= x1 or y2 <= y1:
                    continue
                box_conf = (
                    float(box.conf[0].detach().cpu().item())
                    if getattr(box, "conf", None) is not None
                    else 0.0
                )
                detections.append({"bbox": [x1, y1, x2, y2], "confidence": box_conf})
        output.append(detections)

    # Defensa por si ultralytics devolviera menos resultados que frames.
    while len(output) < len(frames):
        output.append([])
    return output
