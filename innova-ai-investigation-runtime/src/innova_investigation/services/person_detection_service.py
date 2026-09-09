from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .. import config as runtime_config
from ..investigation_api_engine import extract_video_segment, format_seconds
from ..similarity_search import SimilaritySearcher

try:
    from ultralytics import YOLO
except Exception:  # pragma: no cover - optional runtime dependency
    YOLO = None


PERSON_DETECTOR: Any | None = None
INTERACTION_CLASS_IDS = [0, 2, 3, 5, 7]
INTERACTION_VEHICLE_CLASSES = {"car", "truck", "bus", "motorcycle", "motorbike"}


def dt_to_payload(dt: datetime) -> str:
    return dt.isoformat(timespec="seconds")


def _get_person_detector() -> Any:
    global PERSON_DETECTOR
    if PERSON_DETECTOR is not None:
        return PERSON_DETECTOR
    if YOLO is None:
        raise RuntimeError("YOLO no está disponible para rastrear personas.")
    PERSON_DETECTOR = YOLO(str(runtime_config.YOLO_MODEL_PATH))
    return PERSON_DETECTOR


def _detect_people(frame: np.ndarray) -> list[dict[str, Any]]:
    if frame.size == 0:
        return []
    detector = _get_person_detector()
    results = detector.predict(
        frame,
        classes=[0],
        conf=float(getattr(runtime_config, "PERSON_CONFIDENCE_THRESHOLD", 0.35)),
        device=str(getattr(runtime_config, "PERSON_DETECTION_DEVICE", "cpu")),
        verbose=False,
    )
    detections: list[dict[str, Any]] = []
    height, width = frame.shape[:2]
    for result in results:
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            continue
        for box in boxes:
            xyxy = box.xyxy[0].detach().cpu().numpy().astype(int).tolist()
            x1, y1, x2, y2 = xyxy[:4]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(width, x2), min(height, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            conf = float(box.conf[0].detach().cpu().item()) if getattr(box, "conf", None) is not None else 0.0
            detections.append({"bbox": [x1, y1, x2, y2], "confidence": conf})
    return detections


def _detect_interaction_objects(frame: np.ndarray, *, min_confidence: float = 0.28) -> list[dict[str, Any]]:
    if frame.size == 0:
        return []
    detector = _get_person_detector()
    results = detector.predict(
        frame,
        classes=INTERACTION_CLASS_IDS,
        conf=float(min_confidence),
        device=str(getattr(runtime_config, "PERSON_DETECTION_DEVICE", "cpu")),
        verbose=False,
    )
    detections: list[dict[str, Any]] = []
    height, width = frame.shape[:2]
    names = getattr(detector, "names", {}) or {}
    for result in results:
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            continue
        for box in boxes:
            class_id = int(box.cls[0].detach().cpu().item()) if getattr(box, "cls", None) is not None else -1
            class_name = str(names.get(class_id, class_id))
            xyxy = box.xyxy[0].detach().cpu().numpy().astype(int).tolist()
            x1, y1, x2, y2 = xyxy[:4]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(width, x2), min(height, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            conf = float(box.conf[0].detach().cpu().item()) if getattr(box, "conf", None) is not None else 0.0
            detections.append(
                {
                    "classId": class_id,
                    "className": class_name,
                    "confidence": round(conf, 4),
                    "bbox": [x1, y1, x2, y2],
                }
            )
    return detections


def _normalized_roi_to_pixels(frame_shape: tuple[int, int], roi: dict[str, Any]) -> tuple[int, int, int, int]:
    height, width = frame_shape[:2]
    x = float(roi.get("x", 0.0) or 0.0)
    y = float(roi.get("y", 0.0) or 0.0)
    roi_width = float(roi.get("width", 0.0) or 0.0)
    roi_height = float(roi.get("height", 0.0) or 0.0)
    x1 = max(0, min(width - 1, int(round(x * width))))
    y1 = max(0, min(height - 1, int(round(y * height))))
    x2 = max(x1 + 1, min(width, int(round((x + roi_width) * width))))
    y2 = max(y1 + 1, min(height, int(round((y + roi_height) * height))))
    return x1, y1, x2, y2


def _expand_box(box: tuple[int, int, int, int], frame_shape: tuple[int, int], *, scale: float = 0.55) -> tuple[int, int, int, int]:
    height, width = frame_shape[:2]
    x1, y1, x2, y2 = box
    pad_x = int(round((x2 - x1) * scale))
    pad_y = int(round((y2 - y1) * scale))
    return (
        max(0, x1 - pad_x),
        max(0, y1 - pad_y),
        min(width, x2 + pad_x),
        min(height, y2 + pad_y),
    )


def _box_intersection_ratio(a: list[int] | tuple[int, ...], b: list[int] | tuple[int, ...]) -> float:
    ax1, ay1, ax2, ay2 = [float(value) for value in a[:4]]
    bx1, by1, bx2, by2 = [float(value) for value in b[:4]]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
    return float(inter / area_a)


def _annotate_interaction_frame(
    frame: np.ndarray,
    *,
    roi_box: tuple[int, int, int, int],
    expanded_box: tuple[int, int, int, int],
    detections: list[dict[str, Any]],
    label: str,
) -> np.ndarray:
    annotated = frame.copy()
    ex1, ey1, ex2, ey2 = expanded_box
    rx1, ry1, rx2, ry2 = roi_box
    cv2.rectangle(annotated, (ex1, ey1), (ex2, ey2), (90, 120, 255), 2)
    cv2.rectangle(annotated, (rx1, ry1), (rx2, ry2), runtime_config.BRAND_GOLD, 3)
    for detection in detections:
        x1, y1, x2, y2 = [int(value) for value in detection.get("bbox", [0, 0, 0, 0])]
        class_name = str(detection.get("className") or "object")
        confidence = float(detection.get("confidence", 0.0) or 0.0)
        color = (0, 220, 255) if class_name in INTERACTION_VEHICLE_CLASSES else (80, 220, 120)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
        cv2.putText(
            annotated,
            f"{class_name} {confidence:.2f}",
            (x1, max(24, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            color,
            2,
            cv2.LINE_AA,
        )
    cv2.putText(
        annotated,
        label,
        (max(10, rx1), max(28, ry1 - 12)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        runtime_config.BRAND_GOLD,
        2,
        cv2.LINE_AA,
    )
    return annotated


def _scan_clip_for_roi_interactions(
    *,
    video_path: Path,
    output_dir: Path,
    roi: dict[str, Any],
    chunk_start_dt: datetime,
    range_start_dt: datetime,
    sample_every_seconds: float,
    pre_post_seconds: float,
    max_events: int = 8,
    on_progress: Any | None = None,
    should_cancel: Any | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = output_dir / "frames"
    clips_dir = output_dir / "clips"
    frames_dir.mkdir(parents=True, exist_ok=True)
    clips_dir.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"No pude abrir el clip para ROI interaction search: {video_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 1.0)
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration_seconds = total_frames / fps if fps > 0 else 0.0
    frame_step = max(1, int(round(max(float(sample_every_seconds), 0.4) * fps)))

    events: list[dict[str, Any]] = []
    prev_gray: np.ndarray | None = None
    last_event_second = -9999.0
    sampled = 0
    frame_index = 0
    roi_box: tuple[int, int, int, int] | None = None
    expanded_box: tuple[int, int, int, int] | None = None

    try:
        while frame_index < max(total_frames, 1):
            if should_cancel and should_cancel():
                break
            capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
            ok, frame = capture.read()
            if not ok or frame is None:
                frame_index += frame_step
                continue
            sampled += 1
            timestamp_seconds = frame_index / fps if fps else 0.0
            if roi_box is None or expanded_box is None:
                roi_box = _normalized_roi_to_pixels(frame.shape[:2], roi)
                expanded_box = _expand_box(roi_box, frame.shape[:2], scale=0.65)

            ex1, ey1, ex2, ey2 = expanded_box
            roi_frame = frame[ey1:ey2, ex1:ex2]
            if roi_frame.size == 0:
                frame_index += frame_step
                continue
            gray = cv2.cvtColor(cv2.resize(roi_frame, (220, 160), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
            gray = cv2.GaussianBlur(gray, (5, 5), 0)
            motion_score = 0.0
            if prev_gray is not None:
                diff = cv2.absdiff(prev_gray, gray)
                motion_score = float(np.mean(diff) / 255.0)
            prev_gray = gray

            should_probe = motion_score >= 0.030
            if should_probe and (timestamp_seconds - last_event_second) >= max(6.0, pre_post_seconds * 0.65):
                detections = _detect_interaction_objects(frame, min_confidence=0.25)
                relevant: list[dict[str, Any]] = []
                proximity_score = 0.0
                vehicle_near = False
                person_near = False
                assert roi_box is not None and expanded_box is not None
                for detection in detections:
                    bbox = detection.get("bbox") or []
                    if len(bbox) < 4:
                        continue
                    expanded_overlap = _box_intersection_ratio(bbox, expanded_box)
                    roi_overlap = _box_intersection_ratio(bbox, roi_box)
                    if expanded_overlap <= 0.02 and roi_overlap <= 0.0:
                        continue
                    item = dict(detection)
                    item["expandedRoiOverlap"] = round(expanded_overlap, 4)
                    item["targetRoiOverlap"] = round(roi_overlap, 4)
                    relevant.append(item)
                    proximity_score = max(proximity_score, min(1.0, (expanded_overlap * 0.65) + (roi_overlap * 1.2)))
                    class_name = str(item.get("className") or "").lower()
                    vehicle_near = vehicle_near or class_name in INTERACTION_VEHICLE_CLASSES
                    person_near = person_near or class_name == "person"

                if relevant or motion_score >= 0.055:
                    confidence = min(
                        0.98,
                        (motion_score * 9.0)
                        + (0.24 if vehicle_near else 0.0)
                        + (0.10 if person_near else 0.0)
                        + (0.30 * proximity_score),
                    )
                    reasons: list[str] = []
                    if motion_score >= 0.055:
                        reasons.append("strong ROI motion/change")
                    else:
                        reasons.append("ROI motion/change")
                    if vehicle_near:
                        reasons.append("vehicle near selected target")
                    if person_near:
                        reasons.append("person near selected target")
                    if proximity_score > 0.12:
                        reasons.append("object overlaps expanded target area")

                    event_number = len(events) + 1
                    absolute_dt = chunk_start_dt + timedelta(seconds=timestamp_seconds)
                    absolute_seconds = (absolute_dt - range_start_dt).total_seconds()
                    frame_path = frames_dir / f"event_{event_number:03d}_{absolute_dt.strftime('%Y%m%d_%H%M%S')}.jpg"
                    annotated = _annotate_interaction_frame(
                        frame,
                        roi_box=roi_box,
                        expanded_box=expanded_box,
                        detections=relevant,
                        label=f"Interaction candidate {confidence:.2f}",
                    )
                    cv2.imwrite(str(frame_path), annotated)
                    clip_path = clips_dir / f"event_{event_number:03d}_{absolute_dt.strftime('%Y%m%d_%H%M%S')}.mp4"
                    try:
                        clip_path = extract_video_segment(
                            source_video=video_path,
                            output_video=clip_path,
                            start_seconds=max(0.0, timestamp_seconds - pre_post_seconds),
                            end_seconds=min(duration_seconds, timestamp_seconds + pre_post_seconds),
                        )
                    except Exception:
                        clip_path = Path("")

                    events.append(
                        {
                            "eventId": f"roi-event-{event_number:03d}",
                            "timestamp": dt_to_payload(absolute_dt),
                            "timestampSeconds": round(timestamp_seconds, 2),
                            "absoluteSeconds": round(absolute_seconds, 2),
                            "confidence": round(float(confidence), 4),
                            "reason": ", ".join(reasons),
                            "objectsDetected": relevant,
                            "motionScore": round(float(motion_score), 4),
                            "proximityScore": round(float(proximity_score), 4),
                            "frame_path": str(frame_path),
                            "clip_path": str(clip_path) if clip_path else "",
                            "roi": roi,
                        }
                    )
                    last_event_second = timestamp_seconds
                    if len(events) >= max_events:
                        break

            if on_progress and sampled % 6 == 0:
                on_progress(frame_index / max(total_frames, 1))
            frame_index += frame_step
    finally:
        capture.release()

    return {
        "ok": True,
        "durationSeconds": round(duration_seconds, 2),
        "framesReviewed": sampled,
        "events": events,
    }


def _score_person_crop(
    searcher: SimilaritySearcher,
    query_signatures: list[dict[str, Any]],
    crop: np.ndarray,
) -> dict[str, Any]:
    best: dict[str, Any] = {"score": 0.0, "reference_index": 0}
    if crop.size == 0:
        return best
    for ref in query_signatures:
        query = ref["signature"]
        color_score = searcher._compare_histograms(query, crop)
        feature_score = searcher._compare_features(query, crop)
        structure_score = searcher._compare_structure(query, crop)
        aspect_ratio = crop.shape[1] / max(crop.shape[0], 1)
        aspect_score = 1.0 - min(abs(aspect_ratio - query.aspect_ratio) / max(query.aspect_ratio, 1e-6), 1.0)
        score = float(
            (0.34 * color_score)
            + (0.24 * feature_score)
            + (0.26 * structure_score)
            + (0.16 * aspect_score)
        )
        if score > float(best.get("score", 0.0) or 0.0):
            best = {
                "score": round(score, 4),
                "reference_index": int(ref["index"]),
                "reference_path": str(ref["path"]),
                "color_score": round(float(color_score), 4),
                "feature_score": round(float(feature_score), 4),
                "structure_score": round(float(structure_score), 4),
                "aspect_score": round(float(aspect_score), 4),
            }
    return best


def _draw_person_hit(frame: np.ndarray, hit: dict[str, Any]) -> np.ndarray:
    annotated = frame.copy()
    x1, y1, x2, y2 = [int(v) for v in hit.get("bbox", [0, 0, 0, 0])]
    cv2.rectangle(annotated, (x1, y1), (x2, y2), (72, 173, 255), 3)
    label = f"Persona {hit.get('score', 0):.3f}"
    cv2.putText(
        annotated,
        label,
        (x1, max(24, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (18, 28, 40),
        4,
        cv2.LINE_AA,
    )
    cv2.putText(
        annotated,
        label,
        (x1, max(24, y1 - 8)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 230, 156),
        2,
        cv2.LINE_AA,
    )
    return annotated


def _bbox_center(bbox: list[int] | tuple[int, ...]) -> tuple[float, float]:
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def _bbox_iou(a: list[int] | tuple[int, ...], b: list[int] | tuple[int, ...]) -> float:
    ax1, ay1, ax2, ay2 = [float(v) for v in a[:4]]
    bx1, by1, bx2, by2 = [float(v) for v in b[:4]]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1.0, (bx2 - bx1) * (by2 - by1))
    return float(inter / max(1.0, area_a + area_b - inter))


def _group_person_hits_into_tracks(
    hits: list[dict[str, Any]],
    *,
    max_time_gap_seconds: float = 3.0,
    min_iou: float = 0.08,
) -> list[dict[str, Any]]:
    """Collapse repeated frame detections into review-friendly person tracks."""
    tracks: list[dict[str, Any]] = []
    ordered_hits = sorted(
        [item for item in hits if isinstance(item, dict) and item.get("bbox")],
        key=lambda item: float(item.get("absolute_seconds", item.get("timestamp_seconds", 0.0)) or 0.0),
    )
    for hit in ordered_hits:
        bbox = hit.get("bbox") or [0, 0, 0, 0]
        hit_time = float(hit.get("absolute_seconds", hit.get("timestamp_seconds", 0.0)) or 0.0)
        hit_center = _bbox_center(bbox)
        hit_w = max(1.0, float(bbox[2] - bbox[0]))
        hit_h = max(1.0, float(bbox[3] - bbox[1]))
        max_center_shift = max(90.0, ((hit_w * hit_w + hit_h * hit_h) ** 0.5) * 0.85)

        best_track: dict[str, Any] | None = None
        best_score = -1.0
        for track in tracks:
            last_hit = track.get("last_hit") or {}
            last_bbox = last_hit.get("bbox") or []
            if len(last_bbox) < 4:
                continue
            last_time = float(last_hit.get("absolute_seconds", last_hit.get("timestamp_seconds", 0.0)) or 0.0)
            time_gap = abs(hit_time - last_time)
            if time_gap > max_time_gap_seconds:
                continue
            last_center = _bbox_center(last_bbox)
            center_distance = ((hit_center[0] - last_center[0]) ** 2 + (hit_center[1] - last_center[1]) ** 2) ** 0.5
            iou = _bbox_iou(bbox, last_bbox)
            if iou < min_iou and center_distance > max_center_shift:
                continue
            continuity_score = (iou * 3.0) + max(0.0, 1.0 - (center_distance / max_center_shift))
            if continuity_score > best_score:
                best_track = track
                best_score = continuity_score

        if best_track is None:
            track_id = len(tracks) + 1
            best_track = {
                "track_id": track_id,
                "hits": [],
                "last_hit": None,
            }
            tracks.append(best_track)

        hit["track_id"] = int(best_track["track_id"])
        best_track["hits"].append(hit)
        best_track["last_hit"] = hit

    summaries: list[dict[str, Any]] = []
    for track in tracks:
        track_hits = [item for item in track.get("hits", []) if isinstance(item, dict)]
        if not track_hits:
            continue
        best_hit = max(
            track_hits,
            key=lambda item: (
                float(item.get("score", 0.0) or 0.0),
                -float(item.get("absolute_seconds", item.get("timestamp_seconds", 0.0)) or 0.0),
            ),
        )
        first_hit = min(track_hits, key=lambda item: float(item.get("absolute_seconds", 0.0) or 0.0))
        last_hit = max(track_hits, key=lambda item: float(item.get("absolute_seconds", 0.0) or 0.0))
        summaries.append(
            {
                "track_id": int(track["track_id"]),
                "hit_count": len(track_hits),
                "first_seen_seconds": first_hit.get("absolute_seconds"),
                "last_seen_seconds": last_hit.get("absolute_seconds"),
                "first_seen_label": first_hit.get("absolute_label") or first_hit.get("timestamp_label") or "",
                "last_seen_label": last_hit.get("absolute_label") or last_hit.get("timestamp_label") or "",
                "best_score": best_hit.get("score", 0.0),
                "best_hit": best_hit,
                "sample_hits": sorted(
                    track_hits,
                    key=lambda item: (-float(item.get("score", 0.0) or 0.0), float(item.get("absolute_seconds", 0.0) or 0.0)),
                )[:6],
            }
        )
    summaries.sort(
        key=lambda item: (
            -float(item.get("best_score", 0.0) or 0.0),
            -int(item.get("hit_count", 0) or 0),
            float(item.get("first_seen_seconds", 0.0) or 0.0),
        )
    )
    return summaries


def _scan_clip_for_person_references(
    *,
    reference_paths: list[Path],
    video_path: Path,
    output_dir: Path,
    sample_every_seconds: float,
    similarity_threshold: float,
    stage_label: str,
    keep_top: int,
    time_offset_seconds: float = 0.0,
    on_progress: Any | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    crops_dir = output_dir / "person_crops"
    frames_dir = output_dir / "person_frames"
    crops_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)

    searcher = SimilaritySearcher()
    queries: list[dict[str, Any]] = []
    for index, path in enumerate(reference_paths):
        image = cv2.imread(str(path))
        if image is None or image.size == 0:
            continue
        queries.append({"index": index, "path": path, "signature": searcher.build_query_signature(image)})
    if not queries:
        raise RuntimeError("No pude leer las referencias de persona confirmada.")

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"No pude abrir el clip para rastrear persona: {video_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 1.0)
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = total_frames / fps if fps > 0 else 0.0
    frame_step = max(1, int(round(max(float(sample_every_seconds), 0.2) * fps)))

    hits: list[dict[str, Any]] = []
    frame_index = 0
    sampled = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index % frame_step != 0:
                frame_index += 1
                continue

            timestamp = frame_index / fps if fps else 0.0
            people = _detect_people(frame)
            sampled += 1
            if on_progress and sampled % 2 == 0:
                ratio = frame_index / max(total_frames, 1)
                on_progress(stage_label, f"Buscando persona frame {frame_index}/{total_frames}", ratio)

            for person_index, person in enumerate(people, start=1):
                x1, y1, x2, y2 = [int(v) for v in person["bbox"]]
                crop = frame[y1:y2, x1:x2]
                score_payload = _score_person_crop(searcher, queries, crop)
                score = float(score_payload.get("score", 0.0) or 0.0)
                detection_conf = float(person.get("confidence", 0.0) or 0.0)
                final_score = round((0.88 * score) + (0.12 * min(detection_conf, 1.0)), 4)
                if final_score < float(similarity_threshold):
                    continue

                rank_seed = len(hits) + 1
                crop_path = crops_dir / f"hit_{rank_seed:03d}_t_{timestamp:08.2f}s_person_{person_index:02d}_score_{final_score:.3f}.jpg"
                frame_path = frames_dir / f"hit_{rank_seed:03d}_t_{timestamp:08.2f}s_person_{person_index:02d}_score_{final_score:.3f}.jpg"
                cv2.imwrite(str(crop_path), crop)
                cv2.imwrite(str(frame_path), _draw_person_hit(frame, {**person, **score_payload, "score": final_score}))
                hit = {
                    "frame_index": int(frame_index),
                    "timestamp_seconds": round(timestamp, 2),
                    "absolute_seconds": round(time_offset_seconds + timestamp, 2),
                    "timestamp_label": format_seconds(timestamp),
                    "absolute_label": format_seconds(time_offset_seconds + timestamp),
                    "score": final_score,
                    "base_score": round(score, 4),
                    "person_confidence": round(detection_conf, 4),
                    "bbox": [x1, y1, x2, y2],
                    "reference_index": int(score_payload.get("reference_index", 0) or 0),
                    "reference_path": str(score_payload.get("reference_path", "")),
                    "color_score": score_payload.get("color_score", 0.0),
                    "feature_score": score_payload.get("feature_score", 0.0),
                    "structure_score": score_payload.get("structure_score", 0.0),
                    "aspect_score": score_payload.get("aspect_score", 0.0),
                    "crop_path": str(crop_path),
                    "annotated_frame_path": str(frame_path),
                    "person_count": len(people),
                }
                hits.append(hit)
            frame_index += 1
    finally:
        capture.release()

    person_tracks = _group_person_hits_into_tracks(hits)
    track_representatives = [
        track.get("best_hit")
        for track in person_tracks
        if isinstance(track.get("best_hit"), dict)
    ]
    track_representatives.sort(
        key=lambda item: (-float(item.get("score", 0.0)), float(item.get("absolute_seconds", 0.0)))
    )
    hits.sort(key=lambda item: (-float(item.get("score", 0.0)), float(item.get("absolute_seconds", 0.0))))
    top_hits = (track_representatives or hits)[:keep_top]
    earliest = min(top_hits, key=lambda item: float(item.get("absolute_seconds", 0.0))) if top_hits else None
    return {
        "ok": True,
        "stage": stage_label,
        "duration_seconds": round(duration, 2),
        "sample_every_seconds": float(sample_every_seconds),
        "frames_reviewed": sampled,
        "references_used": len(queries),
        "matches_found": len(hits),
        "tracks_found": len(person_tracks),
        "person_tracks": person_tracks,
        "earliest_hit": earliest,
        "top_hits": top_hits,
    }


def _scan_clip_for_person_candidates(
    *,
    video_path: Path,
    output_dir: Path,
    sample_every_seconds: float,
    stage_label: str,
    keep_top: int,
    time_offset_seconds: float = 0.0,
    on_progress: Any | None = None,
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    crops_dir = output_dir / "person_crops"
    frames_dir = output_dir / "person_frames"
    crops_dir.mkdir(parents=True, exist_ok=True)
    frames_dir.mkdir(parents=True, exist_ok=True)

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"No pude abrir el clip para descubrir personas: {video_path}")
    fps = float(capture.get(cv2.CAP_PROP_FPS) or 1.0)
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = total_frames / fps if fps > 0 else 0.0
    frame_step = max(1, int(round(max(float(sample_every_seconds), 0.2) * fps)))

    hits: list[dict[str, Any]] = []
    frame_index = 0
    sampled = 0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame_index % frame_step != 0:
                frame_index += 1
                continue

            timestamp = frame_index / fps if fps else 0.0
            people = _detect_people(frame)
            sampled += 1
            if on_progress and sampled % 2 == 0:
                ratio = frame_index / max(total_frames, 1)
                on_progress(stage_label, f"Detectando personas frame {frame_index}/{total_frames}", ratio)

            frame_area = float(max(1, frame.shape[0] * frame.shape[1]))
            for person_index, person in enumerate(people, start=1):
                x1, y1, x2, y2 = [int(v) for v in person["bbox"]]
                crop = frame[y1:y2, x1:x2]
                if crop.size == 0:
                    continue
                detection_conf = float(person.get("confidence", 0.0) or 0.0)
                area_ratio = float(((x2 - x1) * (y2 - y1)) / frame_area)
                score = round((0.78 * detection_conf) + (0.22 * min(1.0, area_ratio * 9.0)), 4)

                rank_seed = len(hits) + 1
                crop_path = crops_dir / f"candidate_{rank_seed:03d}_t_{timestamp:08.2f}s_person_{person_index:02d}_score_{score:.3f}.jpg"
                frame_path = frames_dir / f"candidate_{rank_seed:03d}_t_{timestamp:08.2f}s_person_{person_index:02d}_score_{score:.3f}.jpg"
                cv2.imwrite(str(crop_path), crop)
                cv2.imwrite(str(frame_path), _draw_person_hit(frame, {**person, "score": score}))
                hits.append(
                    {
                        "frame_index": int(frame_index),
                        "timestamp_seconds": round(timestamp, 2),
                        "absolute_seconds": round(time_offset_seconds + timestamp, 2),
                        "timestamp_label": format_seconds(timestamp),
                        "absolute_label": format_seconds(time_offset_seconds + timestamp),
                        "score": score,
                        "person_confidence": round(detection_conf, 4),
                        "bbox": [x1, y1, x2, y2],
                        "crop_path": str(crop_path),
                        "annotated_frame_path": str(frame_path),
                        "person_count": len(people),
                        "mode": "person_discovery_candidate",
                    }
                )
            frame_index += 1
    finally:
        capture.release()

    person_tracks = _group_person_hits_into_tracks(hits)
    track_representatives = [
        track.get("best_hit")
        for track in person_tracks
        if isinstance(track.get("best_hit"), dict)
    ]
    track_representatives.sort(
        key=lambda item: (
            -float(item.get("score", 0.0)),
            float(item.get("absolute_seconds", 0.0)),
        )
    )
    hits.sort(
        key=lambda item: (
            -float(item.get("score", 0.0)),
            float(item.get("absolute_seconds", 0.0)),
        )
    )
    top_hits = (track_representatives or hits)[:keep_top]
    earliest = min(top_hits, key=lambda item: float(item.get("absolute_seconds", 0.0))) if top_hits else None
    return {
        "ok": True,
        "stage": stage_label,
        "duration_seconds": round(duration, 2),
        "sample_every_seconds": float(sample_every_seconds),
        "frames_reviewed": sampled,
        "references_used": 0,
        "matches_found": len(hits),
        "tracks_found": len(person_tracks),
        "person_tracks": person_tracks,
        "earliest_hit": earliest,
        "top_hits": top_hits,
    }
