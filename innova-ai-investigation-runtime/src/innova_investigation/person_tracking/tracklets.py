"""Agrupacion de detecciones en tracklets usando ByteTrack.

Por que esto cambia el costo del problema
-----------------------------------------
Hoy el runtime scorea *cada deteccion de cada frame* contra la referencia. Un
clip de 12 minutos muestreado cada 2s con 6 personas en cuadro son unas 2.100
comparaciones completas, y la gran mayoria son la misma persona repetida.

ByteTrack asigna un id estable a cada persona mientras esta en cuadro. Con eso
la unidad de trabajo pasa a ser el *tracklet* (una persona en un tramo continuo)
en vez del frame. De cada tracklet se eligen los 3 mejores recortes y solo esos
se scorean. Las 2.100 comparaciones se vuelven ~120.

Limite honesto de ByteTrack
---------------------------
ByteTrack asocia por IoU y movimiento. No tiene modelo de apariencia. Entonces:

* funciona bien con muestreo denso (<= 0.5s), donde las cajas consecutivas se
  solapan;
* se fragmenta con muestreo escaso, porque una persona caminando ya no solapa
  con su caja anterior. Esto se compensa parcialmente inflando las cajas que se
  le entregan al tracker (ver ``motion_gate_scale``), pero no se arregla del
  todo y no hace falta que se arregle;
* nunca reidentifica entre camaras.

Eso no es un problema para el diseno: en la pasada gruesa la fragmentacion es
aceptable, porque ahi solo se pregunta "hay algun candidato en esta ventana".
La identidad de verdad se arma en la pasada de refinamiento, que corre densa.
La identidad entre camaras la resuelven los descriptores, no el tracker.
"""

from __future__ import annotations

import heapq
import warnings
from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np

from .descriptors import sharpness

with warnings.catch_warnings():
    warnings.simplefilter("ignore", FutureWarning)
    import supervision as sv


# Cuantos recortes se conservan por tracklet. Tres da margen para que al menos
# uno agarre a la persona de frente sin inflar la memoria.
DEFAULT_CROPS_PER_TRACKLET = 3


@dataclass(slots=True)
class TrackletCrop:
    frame_index: int
    timestamp_seconds: float
    bbox: tuple[int, int, int, int]
    confidence: float
    quality: float
    image: np.ndarray


@dataclass(slots=True)
class Tracklet:
    track_id: int
    first_seconds: float
    last_seconds: float
    hit_count: int
    best_crops: list[TrackletCrop]
    max_confidence: float
    bbox_last: tuple[int, int, int, int]
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def duration_seconds(self) -> float:
        return max(0.0, self.last_seconds - self.first_seconds)


class _TrackAccumulator:
    """Guarda solo los N mejores recortes de un track, con un heap acotado."""

    __slots__ = ("track_id", "first_seconds", "last_seconds", "hit_count", "max_confidence", "bbox_last", "_heap", "_counter", "_keep")

    def __init__(self, track_id: int, keep: int) -> None:
        self.track_id = track_id
        self.first_seconds = float("inf")
        self.last_seconds = 0.0
        self.hit_count = 0
        self.max_confidence = 0.0
        self.bbox_last: tuple[int, int, int, int] = (0, 0, 0, 0)
        self._heap: list[tuple[float, int, TrackletCrop]] = []
        self._counter = 0
        self._keep = keep

    def add(self, crop: TrackletCrop) -> None:
        self.hit_count += 1
        self.first_seconds = min(self.first_seconds, crop.timestamp_seconds)
        self.last_seconds = max(self.last_seconds, crop.timestamp_seconds)
        self.max_confidence = max(self.max_confidence, crop.confidence)
        self.bbox_last = crop.bbox
        self._counter += 1
        entry = (crop.quality, self._counter, crop)
        if len(self._heap) < self._keep:
            heapq.heappush(self._heap, entry)
        elif crop.quality > self._heap[0][0]:
            heapq.heapreplace(self._heap, entry)

    def build(self) -> Tracklet:
        crops = [item[2] for item in sorted(self._heap, key=lambda item: -item[0])]
        return Tracklet(
            track_id=self.track_id,
            first_seconds=0.0 if self.first_seconds == float("inf") else self.first_seconds,
            last_seconds=self.last_seconds,
            hit_count=self.hit_count,
            best_crops=crops,
            max_confidence=self.max_confidence,
            bbox_last=self.bbox_last,
        )


def _crop_quality(crop_bgr: np.ndarray, confidence: float, area_ratio: float) -> float:
    """Que tan util es este recorte para identificar a la persona.

    Combina tres cosas que si importan: que la deteccion sea segura, que la
    persona ocupe area (lejos = pocos pixeles = poca informacion de ropa) y que
    no este movida.
    """
    blur = sharpness(crop_bgr)
    # La varianza del Laplaciano no tiene tope; se comprime a [0,1] con una
    # saturacion suave alrededor de 150, que es un valor tipico de "nitido".
    blur_score = float(blur / (blur + 150.0))
    area_score = float(min(1.0, area_ratio * 12.0))
    return float(0.45 * confidence + 0.30 * area_score + 0.25 * blur_score)


class TrackletBuilder:
    """Acumula detecciones muestreadas y devuelve tracklets.

    Parameters
    ----------
    sampled_fps:
        Frecuencia real del stream *muestreado*, no la del video. Si se muestrea
        cada 2s, son 0.5. ByteTrack la usa para su ventana de perdida.
    lost_buffer_samples:
        Cuantas muestras seguidas puede desaparecer alguien sin perder su id.
    min_box_height_ratio:
        Descarta cajas mas bajas que esta fraccion del alto del frame. Una
        persona de 12 px de alto no tiene informacion de ropa utilizable, y
        filtrarla temprano ahorra encoding y scoring.
    motion_gate_scale:
        Cuanto se inflan las cajas *solo para el tracker*, para compensar que
        entre dos muestras la persona se movio.

        ByteTrack asocia por IoU. Con muestreo cada 0.5s una persona se desplaza
        del orden de media caja, la IoU cae a ~0.25 y la asociacion falla: en
        ByteTrack los tracks aun sin confirmar se matchean en una tercera ronda
        con un umbral *fijo* de 0.7 de distancia IoU, asi que subir
        ``minimum_matching_threshold`` no ayuda en nada (comprobado en
        scripts/bench_person_tracking.py).

        Inflar las cajas alrededor de su centro sube la IoU al rango donde esa
        ronda si matchea. Las cajas infladas NO salen de aqui: lo que se guarda
        en el tracklet y lo que se recorta para el descriptor son las cajas
        originales. El tracker solo aporta el id.

        Si es None se deduce del muestreo. Se topa a 2.0 a proposito: inflar mas
        empieza a fusionar personas distintas que caminan cerca.
    """

    def __init__(
        self,
        *,
        sampled_fps: float = 0.5,
        lost_buffer_samples: int = 4,
        crops_per_tracklet: int = DEFAULT_CROPS_PER_TRACKLET,
        min_box_height_ratio: float = 0.045,
        track_activation_threshold: float = 0.20,
        minimum_matching_threshold: float = 0.85,
        motion_gate_scale: float | None = None,
    ) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            # ByteTrack calcula max_time_lost = int(frame_rate / 30 * lost_track_buffer).
            # Pasando frame_rate=30 el buffer queda expresado directamente en
            # muestras nuestras, que es lo que se quiere razonar aqui.
            self.tracker = sv.ByteTrack(
                track_activation_threshold=float(track_activation_threshold),
                lost_track_buffer=int(max(1, lost_buffer_samples)),
                minimum_matching_threshold=float(minimum_matching_threshold),
                frame_rate=30,
                minimum_consecutive_frames=1,
            )
        self.sampled_fps = float(sampled_fps)
        if motion_gate_scale is None:
            sample_seconds = 1.0 / max(1e-6, float(sampled_fps))
            motion_gate_scale = 1.0 + min(1.0, sample_seconds / 0.55)
        self.motion_gate_scale = float(max(1.0, min(2.0, motion_gate_scale)))
        self.crops_per_tracklet = int(crops_per_tracklet)
        self.min_box_height_ratio = float(min_box_height_ratio)
        self._tracks: dict[int, _TrackAccumulator] = {}
        self._orphan_id = -1
        self.detections_seen = 0
        self.detections_kept = 0

    def update(
        self,
        *,
        frame: np.ndarray,
        detections: list[dict[str, Any]],
        frame_index: int,
        timestamp_seconds: float,
    ) -> None:
        """Alimenta un frame muestreado.

        ``detections`` usa el mismo formato que ya produce
        ``person_detection_service._detect_people``: ``{"bbox": [x1,y1,x2,y2],
        "confidence": float}``.
        """
        self.detections_seen += len(detections)
        if not detections:
            # ByteTrack necesita saber que este frame no tuvo nada, si no
            # extiende tracks muertos.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                self.tracker.update_with_detections(sv.Detections.empty())
            return

        frame_h, frame_w = frame.shape[:2]
        frame_area = float(max(1, frame_h * frame_w))
        min_height = self.min_box_height_ratio * frame_h

        kept: list[dict[str, Any]] = []
        for det in detections:
            x1, y1, x2, y2 = [int(v) for v in det["bbox"][:4]]
            if (y2 - y1) < min_height or (x2 - x1) < 4:
                continue
            kept.append({"bbox": (x1, y1, x2, y2), "confidence": float(det.get("confidence", 0.0) or 0.0)})

        if not kept:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", FutureWarning)
                self.tracker.update_with_detections(sv.Detections.empty())
            return

        self.detections_kept += len(kept)
        xyxy = np.array([self._inflate(k["bbox"], frame_w, frame_h) for k in kept], dtype=float)
        confidence = np.array([k["confidence"] for k in kept], dtype=float)
        sv_detections = sv.Detections(
            xyxy=xyxy,
            confidence=confidence,
            class_id=np.zeros(len(kept), dtype=int),
            data={"source_index": np.arange(len(kept), dtype=int)},
        )

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            tracked = self.tracker.update_with_detections(sv_detections)

        # ByteTrack puede no devolver todas las detecciones (las de baja
        # confianza que no confirmo). Las que no vuelven se guardan igual con un
        # id negativo propio: en la pasada gruesa una persona vista una sola vez
        # sigue siendo un candidato valido y no se puede botar.
        assigned: dict[int, int] = {}
        tracker_ids = getattr(tracked, "tracker_id", None)
        if tracker_ids is not None and len(tracker_ids):
            source_indexes = tracked.data.get("source_index", [])
            for source_index, tracker_id in zip(source_indexes, tracker_ids, strict=False):
                assigned[int(source_index)] = int(tracker_id)

        for index, item in enumerate(kept):
            track_id = assigned.get(index)
            if track_id is None:
                track_id = self._orphan_id
                self._orphan_id -= 1

            x1, y1, x2, y2 = item["bbox"]
            crop = frame[max(0, y1) : y2, max(0, x1) : x2]
            if crop.size == 0:
                continue
            area_ratio = float(((x2 - x1) * (y2 - y1)) / frame_area)
            quality = _crop_quality(crop, item["confidence"], area_ratio)

            accumulator = self._tracks.get(track_id)
            if accumulator is None:
                accumulator = _TrackAccumulator(track_id, self.crops_per_tracklet)
                self._tracks[track_id] = accumulator
            accumulator.add(
                TrackletCrop(
                    frame_index=int(frame_index),
                    timestamp_seconds=float(timestamp_seconds),
                    bbox=(x1, y1, x2, y2),
                    confidence=item["confidence"],
                    quality=quality,
                    image=crop.copy(),
                )
            )

    def _inflate(self, bbox: tuple[int, int, int, int], frame_w: int, frame_h: int) -> tuple[float, float, float, float]:
        """Infla una caja alrededor de su centro para el gate de movimiento."""
        scale = self.motion_gate_scale
        if scale <= 1.0:
            return tuple(float(v) for v in bbox)  # type: ignore[return-value]
        x1, y1, x2, y2 = [float(v) for v in bbox]
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        half_w, half_h = (x2 - x1) * scale / 2.0, (y2 - y1) * scale / 2.0
        return (
            max(0.0, cx - half_w),
            max(0.0, cy - half_h),
            min(float(frame_w), cx + half_w),
            min(float(frame_h), cy + half_h),
        )

    def build(self) -> list[Tracklet]:
        tracklets = [acc.build() for acc in self._tracks.values() if acc.hit_count > 0]
        tracklets.sort(key=lambda t: t.first_seconds)
        return tracklets

    @property
    def stats(self) -> dict[str, Any]:
        return {
            "detectionsSeen": self.detections_seen,
            "detectionsKept": self.detections_kept,
            "tracklets": len(self._tracks),
            "motionGateScale": round(self.motion_gate_scale, 2),
        }


def merge_adjacent_tracklets(
    tracklets: Iterable[Tracklet],
    *,
    max_gap_seconds: float = 6.0,
) -> list[Tracklet]:
    """Une tracklets contiguos del mismo id separados por un hueco corto.

    ByteTrack ya reusa ids, pero cuando alguien pasa detras de una columna se
    genera un id nuevo. Esto no lo arregla del todo a proposito: unir por
    tiempo sin mirar apariencia mezclaria personas distintas. Solo colapsa
    fragmentos que comparten id.
    """
    by_id: dict[int, list[Tracklet]] = {}
    for tracklet in tracklets:
        by_id.setdefault(tracklet.track_id, []).append(tracklet)

    merged: list[Tracklet] = []
    for track_id, group in by_id.items():
        group.sort(key=lambda t: t.first_seconds)
        current = group[0]
        for nxt in group[1:]:
            if nxt.first_seconds - current.last_seconds <= max_gap_seconds:
                crops = sorted(current.best_crops + nxt.best_crops, key=lambda c: -c.quality)
                current = Tracklet(
                    track_id=track_id,
                    first_seconds=current.first_seconds,
                    last_seconds=max(current.last_seconds, nxt.last_seconds),
                    hit_count=current.hit_count + nxt.hit_count,
                    best_crops=crops[:DEFAULT_CROPS_PER_TRACKLET],
                    max_confidence=max(current.max_confidence, nxt.max_confidence),
                    bbox_last=nxt.bbox_last,
                )
            else:
                merged.append(current)
                current = nxt
        merged.append(current)

    merged.sort(key=lambda t: t.first_seconds)
    return merged
