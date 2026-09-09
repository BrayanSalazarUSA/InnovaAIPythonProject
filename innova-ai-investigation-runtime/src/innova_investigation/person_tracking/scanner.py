"""Escaner de clips para rastreo de personas.

Las cuatro decisiones que hacen esto rapido
-------------------------------------------

1. **Decode-skip real.** El runtime actual hace ``cap.read()`` en cada frame y
   luego descarta por modulo. ``read()`` es ``grab()`` + ``retrieve()``, y
   ``retrieve()`` es la parte cara (decodifica el frame). Muestreando cada 2s
   sobre video a 20fps se estaban decodificando 40 frames por cada uno usado.
   Aqui se llama ``grab()`` para avanzar y ``retrieve()`` solo en las muestras.

2. **YOLO por lotes.** Se acumulan N frames muestreados y se hace una sola
   llamada a ``predict``.

3. **ByteTrack.** Convierte miles de detecciones en decenas de tracklets. El
   scoring de apariencia se paga una vez por tracklet, no una por frame.

4. **Cascada de filtros.** Antes del scoring completo cada tracklet pasa por un
   filtro de distancia de color en Lab que cuesta microsegundos. En un pasillo
   real descarta la gran mayoria de la gente que no viste como el objetivo.

Y una decision que lo hace preciso: el barrido grueso no intenta encontrar al
sujeto, solo decide donde vale la pena mirar de cerca. El refinamiento denso
corre unicamente sobre esas ventanas.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

from .descriptors import AppearanceSignature
from .detector import detect_people_batch
from .gallery import ReferenceGallery
from .tracklets import Tracklet, TrackletBuilder, merge_adjacent_tracklets


ProgressCallback = Callable[[str, str, float], None]
CancelCallback = Callable[[], bool]

DEFAULT_BATCH_SIZE = 12


@dataclass(slots=True)
class Candidate:
    """Un tracklet que sobrevivio la cascada y tiene score de identidad."""

    track_id: int
    score: float
    raw_score: float
    gate_distance: float
    first_seconds: float
    last_seconds: float
    hit_count: int
    confidence: float
    bbox: tuple[int, int, int, int]
    frame_index: int
    timestamp_seconds: float
    crop: np.ndarray | None = field(default=None, repr=False)
    crop_path: str = ""
    frame_path: str = ""
    clip_path: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def to_payload(self) -> dict[str, Any]:
        return {
            "trackId": int(self.track_id),
            "score": round(float(self.score), 4),
            "rawScore": round(float(self.raw_score), 4),
            "gateDistance": round(float(self.gate_distance), 2),
            "firstSeconds": round(float(self.first_seconds), 2),
            "lastSeconds": round(float(self.last_seconds), 2),
            "durationSeconds": round(float(max(0.0, self.last_seconds - self.first_seconds)), 2),
            "hitCount": int(self.hit_count),
            "detectionConfidence": round(float(self.confidence), 4),
            "bbox": [int(v) for v in self.bbox],
            "frameIndex": int(self.frame_index),
            "timestampSeconds": round(float(self.timestamp_seconds), 2),
            **self.meta,
        }


@dataclass(slots=True)
class ScanStats:
    frames_total: int = 0
    frames_sampled: int = 0
    frames_decoded: int = 0
    detections: int = 0
    tracklets: int = 0
    gated_out: int = 0
    scored: int = 0
    seek_fallbacks: int = 0
    seconds_decode: float = 0.0
    seconds_detect: float = 0.0
    seconds_score: float = 0.0
    seconds_total: float = 0.0

    def to_payload(self) -> dict[str, Any]:
        return {
            "framesTotal": self.frames_total,
            "framesSampled": self.frames_sampled,
            "framesDecoded": self.frames_decoded,
            "decodeSavedRatio": round(
                1.0 - (self.frames_decoded / self.frames_total) if self.frames_total else 0.0, 4
            ),
            "detections": self.detections,
            "tracklets": self.tracklets,
            "trackletsGatedOut": self.gated_out,
            "trackletsScored": self.scored,
            "seekFallbacks": self.seek_fallbacks,
            "secondsDecode": round(self.seconds_decode, 3),
            "secondsDetect": round(self.seconds_detect, 3),
            "secondsScore": round(self.seconds_score, 3),
            "secondsTotal": round(self.seconds_total, 3),
        }


def _open_capture(video_path: Path) -> tuple[cv2.VideoCapture, float, int]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"No pude abrir el clip para rastrear persona: {video_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 0.1:
        fps = 20.0  # Algunos clips de NVR no reportan fps; 20 es lo tipico.
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    return capture, fps, total_frames


def collect_tracklets(
    *,
    video_path: Path,
    sample_every_seconds: float,
    start_seconds: float = 0.0,
    end_seconds: float | None = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    stage_label: str = "person_scan",
    detector_confidence: float | None = None,
    min_box_height_ratio: float = 0.045,
    on_progress: ProgressCallback | None = None,
    should_cancel: CancelCallback | None = None,
    stats: ScanStats | None = None,
) -> tuple[list[Tracklet], ScanStats]:
    """Recorre el clip y devuelve tracklets de persona.

    ``start_seconds``/``end_seconds`` permiten re-escanear una ventana sin tener
    que extraer un archivo aparte con ffmpeg, que es lo que hace hoy el flujo de
    ``track-person`` y cuesta varios segundos por ventana.
    """
    started = time.perf_counter()
    stats = stats or ScanStats()
    capture, fps, total_frames = _open_capture(video_path)

    step = max(1, int(round(max(float(sample_every_seconds), 0.05) * fps)))
    first_frame = max(0, int(round(start_seconds * fps)))
    last_frame = total_frames if end_seconds is None else min(total_frames, int(round(end_seconds * fps)))
    if last_frame <= 0:
        last_frame = total_frames

    builder = TrackletBuilder(
        sampled_fps=fps / step,
        lost_buffer_samples=max(2, int(round(6.0 / max(0.05, sample_every_seconds)))),
        min_box_height_ratio=min_box_height_ratio,
    )

    batch_frames: list[np.ndarray] = []
    batch_meta: list[tuple[int, float]] = []
    span = max(1, last_frame - first_frame)
    start_frame = first_frame

    def flush() -> None:
        if not batch_frames:
            return
        detect_started = time.perf_counter()
        results = detect_people_batch(batch_frames, confidence=detector_confidence)
        stats.seconds_detect += time.perf_counter() - detect_started
        for frame, (frame_index, timestamp), detections in zip(batch_frames, batch_meta, results, strict=False):
            stats.detections += len(detections)
            builder.update(
                frame=frame,
                detections=detections,
                frame_index=frame_index,
                timestamp_seconds=timestamp,
            )
        batch_frames.clear()
        batch_meta.clear()

    try:
        # --- posicionarse al inicio de la ventana ---------------------------
        #
        # cv2.set(POS_FRAMES) no es de fiar en clips de NVR: son H.264/H.265 con
        # GOP largo, y OpenCV aterriza en el keyframe anterior, mucho mas atras,
        # o directamente no se mueve. Cuando eso pasa en silencio, la pasada de
        # refinamiento escanea un tramo donde el sujeto no esta y devuelve cero,
        # que es exactamente lo que se vio en el job d02c170c... ("Permanencia
        # 0.0s / Detecciones 1": el refinamiento no encontro nada y el resultado
        # cayo de vuelta a las detecciones sueltas de la pasada gruesa).
        #
        # Asi que se verifica donde aterrizo de verdad, y si quedo lejos se
        # avanza secuencialmente con grab(), que es mas lento pero siempre
        # correcto. En cualquier caso los timestamps se calculan desde la
        # posicion REAL, nunca desde la pedida.
        seek_fallback = False
        if first_frame > 0:
            capture.set(cv2.CAP_PROP_POS_FRAMES, first_frame)
            landed = int(capture.get(cv2.CAP_PROP_POS_FRAMES) or 0)
            tolerance = max(step, int(round(fps)))
            if abs(landed - first_frame) > tolerance:
                seek_fallback = True
                capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                landed = 0
                while landed < first_frame and capture.grab():
                    landed += 1
            start_frame = landed
        else:
            start_frame = 0

        stats.seek_fallbacks += 1 if seek_fallback else 0

        frame_index = start_frame
        decode_started = time.perf_counter()
        while frame_index < last_frame:
            if should_cancel is not None and should_cancel():
                break

            # grab() avanza el decodificador sin reconstruir la imagen.
            if not capture.grab():
                break

            if (frame_index - start_frame) % step == 0:
                ok, frame = capture.retrieve()
                if ok and frame is not None:
                    stats.frames_decoded += 1
                    stats.frames_sampled += 1
                    batch_frames.append(frame)
                    batch_meta.append((frame_index, frame_index / fps))
                    if len(batch_frames) >= batch_size:
                        stats.seconds_decode += time.perf_counter() - decode_started
                        flush()
                        if on_progress is not None:
                            ratio = (frame_index - start_frame) / span
                            on_progress(
                                stage_label,
                                f"Analizando {frame_index}/{last_frame} | tracklets: {len(builder._tracks)}",
                                float(max(0.0, min(1.0, ratio))),
                            )
                        decode_started = time.perf_counter()
            frame_index += 1

        stats.seconds_decode += time.perf_counter() - decode_started
        flush()
    finally:
        capture.release()

    tracklets = merge_adjacent_tracklets(builder.build())
    stats.frames_total += span
    stats.tracklets += len(tracklets)
    stats.seconds_total += time.perf_counter() - started
    return tracklets, stats


def score_tracklets(
    tracklets: list[Tracklet],
    gallery: ReferenceGallery,
    *,
    stats: ScanStats | None = None,
) -> list[Candidate]:
    """Aplica la cascada: gate barato -> scoring completo.

    Solo se scorean los mejores recortes de cada tracklet, no todos sus frames.
    """
    stats = stats or ScanStats()
    started = time.perf_counter()
    candidates: list[Candidate] = []

    for tracklet in tracklets:
        best: tuple[float, Any, Any] | None = None
        passed_any = False

        for crop in tracklet.best_crops:
            signature: AppearanceSignature | None = gallery.encoder.encode(crop.image)
            if signature is None:
                continue
            passed, gate_distance = gallery.gate(signature)
            if not passed:
                continue
            passed_any = True
            match = gallery.score(signature)
            if best is None or match.score > best[0]:
                best = (match.score, match, crop)

        if not passed_any or best is None:
            stats.gated_out += 1
            continue

        stats.scored += 1
        _score, match, crop = best
        candidates.append(
            Candidate(
                track_id=tracklet.track_id,
                score=match.score,
                raw_score=match.raw_score,
                gate_distance=match.gate_distance,
                first_seconds=tracklet.first_seconds,
                last_seconds=tracklet.last_seconds,
                hit_count=tracklet.hit_count,
                confidence=crop.confidence,
                bbox=crop.bbox,
                frame_index=crop.frame_index,
                timestamp_seconds=crop.timestamp_seconds,
                crop=crop.image,
            )
        )

    candidates.sort(key=lambda c: (-c.score, c.first_seconds))
    stats.seconds_score += time.perf_counter() - started
    return candidates


def _merge_windows(
    windows: list[tuple[float, float]],
    *,
    pad: float,
    limit: float,
) -> list[tuple[float, float]]:
    if not windows:
        return []
    padded = sorted((max(0.0, s - pad), min(limit, e + pad)) for s, e in windows)
    merged: list[tuple[float, float]] = [padded[0]]
    for start, end in padded[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end:
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))
    return merged


def _candidate_iou(a: Candidate, b: Candidate) -> float:
    ax1, ay1, ax2, ay2 = [float(v) for v in a.bbox[:4]]
    bx1, by1, bx2, by2 = [float(v) for v in b.bbox[:4]]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
    return float(inter / max(1.0, area_a + area_b - inter))


def _dedupe_candidates(
    candidates: list[Candidate],
    *,
    coarse_step_seconds: float,
    keep_top: int,
    min_iou: float = 0.25,
) -> list[Candidate]:
    """Colapsa candidatos que son la misma aparicion.

    Antes esto usaba una tolerancia fija de 1.0 segundos. En el job
    d02c170c... aparecieron dos tarjetas para una sola aparicion, separadas por
    1.2 segundos: se escaparon por 0.2s. Y no podia ser de otra forma, porque
    una tolerancia fija no sabe nada del muestreo: si se muestrea cada 2s, dos
    detecciones de la misma persona pueden estar hasta 2s aparte por
    construccion.

    Ahora la ventana se ata al paso de muestreo, y ademas se exige solape de
    cajas: dos personas distintas en el mismo instante en puntos distintos del
    pasillo no se fusionan, aunque coincidan en el tiempo.

    De cada grupo se conserva el candidato mas informativo: primero el que tiene
    mas detecciones (el refinado trae duracion real), y a igualdad, el de mejor
    score.
    """
    if not candidates:
        return []

    # Ventana generosa: 1.5 pasos de la pasada gruesa, con un piso de 2s para
    # que a muestreos finos siga colapsando la misma aparicion.
    window = max(2.0, float(coarse_step_seconds) * 1.5)

    ordered = sorted(
        candidates,
        key=lambda c: (-int(c.hit_count), -float(c.score), float(c.first_seconds)),
    )

    tolerance = max(1.0, float(coarse_step_seconds) * 0.5)

    kept: list[Candidate] = []
    for candidate in ordered:
        duplicate = False
        for other in kept:
            time_gap = max(
                0.0,
                max(candidate.first_seconds, other.first_seconds)
                - min(candidate.last_seconds, other.last_seconds),
            )

            # Caso 1: dos detecciones sueltas de la misma aparicion. Cerca en el
            # tiempo NO alcanza (dos personas distintas pueden estar en cuadro
            # en el mismo instante), asi que decide el solape de cajas.
            if time_gap <= window and _candidate_iou(candidate, other) >= min_iou:
                duplicate = True
                break

            # Caso 2: una deteccion suelta que cae DENTRO de un tramo ya
            # aceptado. Aqui el solape de cajas no sirve: un tracklet de 7
            # segundos tiene una sola caja representativa, y la persona se movio
            # durante esos 7 segundos, asi que la IoU da casi cero contra una
            # deteccion del principio o del final del mismo tramo.
            #
            # Lo que vale es que el refinamiento ya barrio esa ventana de forma
            # densa: lo que la pasada gruesa vio ahi ya esta representado por el
            # tramo. Se exige que el contenedor tenga duracion real y que el
            # contenido sea un instante, para no fusionar dos tramos de personas
            # distintas que coinciden en el tiempo.
            container_has_span = (other.last_seconds - other.first_seconds) > 0.01
            candidate_is_instant = (candidate.last_seconds - candidate.first_seconds) <= 0.01
            if (
                container_has_span
                and candidate_is_instant
                and (other.first_seconds - tolerance)
                <= candidate.first_seconds
                <= (other.last_seconds + tolerance)
            ):
                duplicate = True
                break

        if not duplicate:
            kept.append(candidate)

    kept.sort(key=lambda c: (-float(c.score), float(c.first_seconds)))
    return kept[:keep_top]


def scan_clip_for_target(
    *,
    video_path: Path,
    gallery: ReferenceGallery,
    coarse_step_seconds: float = 2.0,
    refine_step_seconds: float = 0.4,
    coarse_score_floor: float | None = None,
    refine_window_pad: float = 8.0,
    max_refine_windows: int = 8,
    keep_top: int = 12,
    stage_label: str = "person_scan",
    on_progress: ProgressCallback | None = None,
    should_cancel: CancelCallback | None = None,
) -> dict[str, Any]:
    """Barrido en dos pasadas sobre un clip.

    Pasada 1 (gruesa): muestreo escaso sobre todo el clip. No busca acertar,
    busca decidir donde mirar. Su umbral es deliberadamente permisivo.

    Pasada 2 (fina): solo sobre las ventanas que la pasada 1 marco. Aqui el
    muestreo denso hace que ByteTrack funcione bien y los tracklets sean
    segmentos reales con duracion, no detecciones sueltas.
    """
    stats = ScanStats()
    _capture, fps, total_frames = _open_capture(video_path)
    _capture.release()
    duration = total_frames / fps if fps else 0.0

    # El piso de la pasada gruesa va por debajo del umbral de match: mejor
    # abrir de mas una ventana barata que perder al sujeto.
    floor = (
        float(coarse_score_floor)
        if coarse_score_floor is not None
        else max(0.18, gallery.match_threshold - 0.16)
    )

    coarse_tracklets, stats = collect_tracklets(
        video_path=video_path,
        sample_every_seconds=coarse_step_seconds,
        batch_size=DEFAULT_BATCH_SIZE,
        stage_label=f"{stage_label}_coarse",
        on_progress=on_progress,
        should_cancel=should_cancel,
        stats=stats,
    )
    coarse_candidates = score_tracklets(coarse_tracklets, gallery, stats=stats)
    promising = [c for c in coarse_candidates if c.score >= floor]

    windows = _merge_windows(
        [(c.first_seconds, c.last_seconds) for c in promising[:max_refine_windows]],
        pad=refine_window_pad,
        limit=duration or 1e9,
    )

    refined: list[Candidate] = []
    for index, (start, end) in enumerate(windows, start=1):
        if should_cancel is not None and should_cancel():
            break
        if on_progress is not None:
            on_progress(
                f"{stage_label}_refine",
                f"Refinando ventana {index}/{len(windows)} ({start:.0f}s-{end:.0f}s)",
                float(index) / float(max(1, len(windows))),
            )
        window_tracklets, stats = collect_tracklets(
            video_path=video_path,
            sample_every_seconds=refine_step_seconds,
            start_seconds=start,
            end_seconds=end,
            batch_size=DEFAULT_BATCH_SIZE,
            stage_label=f"{stage_label}_refine",
            should_cancel=should_cancel,
            stats=stats,
        )
        refined.extend(score_tracklets(window_tracklets, gallery, stats=stats))

    # Antes esto era `refined or promising`: si el refinamiento devolvia algo,
    # los candidatos gruesos se tiraban enteros. Eso perdia apariciones que la
    # pasada gruesa habia visto y la fina no (el sujeto entra y sale del cuadro
    # dentro de la ventana, o queda ocluido justo en las muestras densas).
    #
    # Ahora se combinan las dos y la deduplicacion decide: cuando dos candidatos
    # son la misma aparicion se conserva el mas informativo, que casi siempre es
    # el refinado porque trae duracion y varias detecciones.
    final = _dedupe_candidates(
        refined + promising,
        coarse_step_seconds=coarse_step_seconds,
        keep_top=keep_top,
    )

    return {
        "ok": True,
        "durationSeconds": round(duration, 2),
        "coarseStepSeconds": float(coarse_step_seconds),
        "refineStepSeconds": float(refine_step_seconds),
        "coarseFloor": round(float(floor), 4),
        "matchThreshold": round(float(gallery.match_threshold), 4),
        "refineWindows": [[round(s, 2), round(e, 2)] for s, e in windows],
        "coarseCandidates": len(coarse_candidates),
        "promisingCandidates": len(promising),
        "refinedCandidates": len(refined),
        "candidates": final,
        "stats": stats.to_payload(),
    }
