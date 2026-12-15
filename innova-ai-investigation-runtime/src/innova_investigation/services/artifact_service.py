from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from fastapi import Request

from .. import config as runtime_config
from ..core.job_store import JobState
from ..investigation_api_engine import ensure_openable_clip


VIDEO_ARTIFACT_EXTENSIONS = {".mp4", ".dav", ".avi", ".mov", ".mkv", ".264", ".h264"}
BROWSER_TRANSCODE_MAX_BYTES = max(
    1,
    int(float(os.getenv("INNOVA_BROWSER_TRANSCODE_MAX_MB", "80") or 80) * 1024 * 1024),
)


def artifact_url(job: JobState, relative_path: Path) -> str:
    rel = relative_path.as_posix().lstrip("/")
    return f"{job.base_url}/investigation/artifacts/{job.job_id}/{rel}"


def resolve_public_api_base(request: Request) -> str:
    configured = str(getattr(runtime_config, "PUBLIC_API_BASE_URL", "") or "").strip().rstrip("/")
    if configured:
        return configured

    base = str(request.base_url).rstrip("/")
    forwarded_prefix = str(request.headers.get("x-forwarded-prefix", "") or "").strip().rstrip("/")
    if forwarded_prefix:
        return f"{base}{forwarded_prefix}"
    return f"{base}/api"


def artifact_url_for_path(job: JobState, path: str | Path | None) -> str:
    if not path:
        return ""
    try:
        p = Path(path)
        if p.exists():
            return artifact_url(job, p.relative_to(job.job_dir))
    except Exception:
        return ""
    return ""


def artifact_url_for_openable_video_path(job: JobState, path: str | Path | None) -> str:
    if not path:
        return ""
    try:
        source = Path(path)
        if not source.exists():
            return ""
        if source.suffix.lower() not in VIDEO_ARTIFACT_EXTENSIONS:
            return artifact_url(job, source.relative_to(job.job_dir))
        if source.stat().st_size > BROWSER_TRANSCODE_MAX_BYTES:
            return artifact_url(job, source.relative_to(job.job_dir))
        browser_candidate = source.parent / f"{source.stem}_browser.mp4"
        if browser_candidate.exists() and browser_candidate.resolve() != source.resolve():
            openable = ensure_openable_clip(browser_candidate, output_dir=browser_candidate.parent)
            return artifact_url(job, openable.relative_to(job.job_dir))
        openable = ensure_openable_clip(source, output_dir=source.parent)
        return artifact_url(job, openable.relative_to(job.job_dir))
    except Exception:
        return ""


def artifact_url_for_media_path(job: JobState, path: str | Path | None) -> str:
    try:
        p = Path(path) if path else None
    except Exception:
        return ""
    if p is not None and p.suffix.lower() in VIDEO_ARTIFACT_EXTENSIONS:
        return artifact_url_for_openable_video_path(job, p)
    return artifact_url_for_path(job, p)


def media_url_from_payload(job: JobState, payload: dict[str, Any], path_key: str = "path", url_key: str = "url") -> str:
    path_value = payload.get(path_key)
    try:
        path = Path(path_value) if path_value else None
    except Exception:
        path = None
    if path is not None and path.suffix.lower() in VIDEO_ARTIFACT_EXTENSIONS:
        video_url = artifact_url_for_openable_video_path(job, path)
        if video_url:
            return video_url
    existing_url = str(payload.get(url_key) or "").strip()
    if existing_url:
        return existing_url
    return artifact_url_for_media_path(job, path_value)


def append_unique_url(values: list[str], url: str) -> None:
    normalized = str(url or "").strip()
    if normalized and normalized not in values:
        values.append(normalized)


def enrich_path_url(job: JobState, payload: dict[str, Any], path_key: str, url_key: str | None = None) -> dict[str, Any]:
    updated = dict(payload)
    url = artifact_url_for_media_path(job, updated.get(path_key))
    if url:
        updated[url_key or path_key.replace("_path", "_url")] = url
    return updated


def convert_report_paths(job: JobState, report: dict[str, Any]) -> dict[str, Any]:
    def convert_hit(hit: dict[str, Any]) -> dict[str, Any]:
        updated = dict(hit)
        for key in ["crop_path", "annotated_frame_path", "clip_path"]:
            path = str(updated.get(key, "") or "").strip()
            if not path:
                continue
            try:
                p = Path(path)
                if p.exists():
                    if p.suffix.lower() in VIDEO_ARTIFACT_EXTENSIONS:
                        url = artifact_url_for_openable_video_path(job, p)
                    else:
                        url = artifact_url(job, p.relative_to(job.job_dir))
                    if url:
                        updated[key.replace("_path", "_url")] = url
            except Exception:
                continue

        people = updated.get("associated_people") or []
        if isinstance(people, list):
            converted_people = []
            for person in people:
                if not isinstance(person, dict):
                    continue
                p2 = dict(person)
                crop_path = str(p2.get("crop_path", "") or "").strip()
                if crop_path:
                    try:
                        pth = Path(crop_path)
                        if pth.exists():
                            p2["crop_url"] = artifact_url(job, pth.relative_to(job.job_dir))
                    except Exception:
                        pass
                converted_people.append(p2)
            updated["associated_people"] = converted_people
        return updated

    updated_report = dict(report)
    top = updated_report.get("top_hits") or []
    if isinstance(top, list):
        updated_report["top_hits"] = [convert_hit(item) for item in top if isinstance(item, dict)]
    earliest = updated_report.get("earliest_hit")
    if isinstance(earliest, dict):
        updated_report["earliest_hit"] = convert_hit(earliest)
    tracks = updated_report.get("person_tracks") or []
    if isinstance(tracks, list):
        converted_tracks: list[dict[str, Any]] = []
        for track in tracks:
            if not isinstance(track, dict):
                continue
            updated_track = dict(track)
            best_hit = updated_track.get("best_hit")
            if isinstance(best_hit, dict):
                updated_track["best_hit"] = convert_hit(best_hit)
            sample_hits = updated_track.get("sample_hits") or []
            if isinstance(sample_hits, list):
                updated_track["sample_hits"] = [convert_hit(item) for item in sample_hits if isinstance(item, dict)]
            updated_track.pop("hits", None)
            updated_track.pop("last_hit", None)
            converted_tracks.append(updated_track)
        updated_report["person_tracks"] = converted_tracks
    return updated_report


def build_report_artifacts(job: JobState, result: dict[str, Any]) -> dict[str, Any]:
    artifacts: dict[str, Any] = {}

    clip = result.get("clip")
    if isinstance(clip, dict):
        url = media_url_from_payload(job, clip)
        if url:
            artifacts["object_source_clip_url"] = url
            artifacts["object_clip_url"] = url

    moment_clip = result.get("object_moment_clip")
    if isinstance(moment_clip, dict):
        url = media_url_from_payload(job, moment_clip)
        if url:
            artifacts["object_moment_clip_url"] = url

    deep = result.get("deep")
    if isinstance(deep, dict):
        analysis_video_urls: list[str] = []
        for url_key in ["annotated_video_url"]:
            append_unique_url(analysis_video_urls, str(deep.get(url_key) or ""))
        for path_key in ["annotated_video_path"]:
            append_unique_url(analysis_video_urls, artifact_url_for_openable_video_path(job, deep.get(path_key)))
        if analysis_video_urls:
            artifacts["object_analysis_video_url"] = analysis_video_urls[0]
            artifacts["object_analysis_video_urls"] = analysis_video_urls

        matches = deep.get("matches") or []
        if isinstance(matches, list) and not artifacts.get("object_moment_clip_url"):
            clip_urls: list[str] = []
            for match in matches:
                if not isinstance(match, dict):
                    continue
                append_unique_url(clip_urls, str(match.get("clip_url") or ""))
                append_unique_url(clip_urls, artifact_url_for_openable_video_path(job, match.get("clip_path")))
            if clip_urls:
                artifacts.setdefault("object_moment_clip_url", clip_urls[0])
                artifacts["object_moment_clip_urls"] = clip_urls

    person_track = result.get("person_track")
    if isinstance(person_track, dict):
        track_clip = person_track.get("clip")
        if isinstance(track_clip, dict):
            url = media_url_from_payload(job, track_clip)
            if url:
                artifacts["person_tracking_source_clip_url"] = url

        tracking_clip = person_track.get("tracking_clip")
        if isinstance(tracking_clip, dict):
            url = media_url_from_payload(job, tracking_clip)
            if url:
                artifacts["person_tracking_moment_clip_url"] = url
                artifacts["person_tracking_clip_url"] = url

        track_deep = person_track.get("deep")
        if isinstance(track_deep, dict):
            matches = track_deep.get("matches") or track_deep.get("top_hits") or []
            if isinstance(matches, list):
                tracking_clip_urls: list[str] = []
                frame_urls = [
                    str(match.get("annotated_frame_url"))
                    for match in matches
                    if isinstance(match, dict) and str(match.get("annotated_frame_url") or "").strip()
                ]
                crop_urls = [
                    str(match.get("crop_url"))
                    for match in matches
                    if isinstance(match, dict) and str(match.get("crop_url") or "").strip()
                ]
                for match in matches:
                    if not isinstance(match, dict):
                        continue
                    append_unique_url(tracking_clip_urls, str(match.get("clip_url") or ""))
                    append_unique_url(tracking_clip_urls, artifact_url_for_openable_video_path(job, match.get("clip_path")))
                if tracking_clip_urls:
                    artifacts.setdefault("person_tracking_moment_clip_url", tracking_clip_urls[0])
                    artifacts["person_tracking_moment_clip_urls"] = tracking_clip_urls
                if frame_urls:
                    artifacts["person_tracking_frame_url"] = frame_urls[0]
                    artifacts["person_tracking_frame_urls"] = frame_urls
                if crop_urls:
                    artifacts["person_tracking_crop_url"] = crop_urls[0]
                    artifacts["person_tracking_crop_urls"] = crop_urls

    return artifacts


def rewrite_paths_to_urls(job: JobState, payload: dict[str, Any]) -> dict[str, Any]:
    def convert_hit(hit: dict[str, Any], *, include_clip: bool = True) -> dict[str, Any]:
        updated = dict(hit)
        for key in ["crop_path", "annotated_frame_path", "clip_path"]:
            if key == "clip_path" and not include_clip:
                continue
            path = str(updated.get(key, "") or "").strip()
            if not path:
                continue
            try:
                p = Path(path)
                if p.exists():
                    if p.suffix.lower() in VIDEO_ARTIFACT_EXTENSIONS:
                        url = artifact_url_for_openable_video_path(job, p)
                    else:
                        url = artifact_url(job, p.relative_to(job.job_dir))
                    if url:
                        updated[key.replace("_path", "_url")] = url
            except Exception:
                continue
        return updated

    def convert_people(match: dict[str, Any]) -> dict[str, Any]:
        updated = dict(match)
        people = updated.get("associated_people") or []
        if isinstance(people, list):
            converted = []
            for person in people:
                if not isinstance(person, dict):
                    continue
                p2 = dict(person)
                crop_path = str(p2.get("crop_path", "") or "").strip()
                if crop_path:
                    try:
                        pth = Path(crop_path)
                        if pth.exists():
                            p2["crop_url"] = artifact_url(job, pth.relative_to(job.job_dir))
                    except Exception:
                        pass
                converted.append(p2)
            updated["associated_people"] = converted
        return updated

    result = dict(payload)
    clip = result.get("clip")
    if isinstance(clip, dict):
        result["clip"] = enrich_path_url(job, clip, "path", "url")
    object_moment_clip = result.get("object_moment_clip")
    if isinstance(object_moment_clip, dict):
        result["object_moment_clip"] = enrich_path_url(job, object_moment_clip, "path", "url")

    for report_key in ["coarse_report", "refine_report"]:
        report = result.get(report_key)
        if isinstance(report, dict):
            report2 = dict(report)
            top = report2.get("top_hits") or []
            if isinstance(top, list):
                report2["top_hits"] = [convert_hit(item) for item in top if isinstance(item, dict)]
            earliest = report2.get("earliest_hit")
            if isinstance(earliest, dict):
                report2["earliest_hit"] = convert_hit(earliest)
            result[report_key] = report2

    static_discovery = result.get("static_discovery")
    if isinstance(static_discovery, dict):
        discovery2 = dict(static_discovery)
        checks = discovery2.get("checks") or []
        if isinstance(checks, list):
            converted_checks = []
            for check in checks:
                if not isinstance(check, dict):
                    continue
                check2 = dict(check)
                clip = check2.get("clip")
                if isinstance(clip, dict):
                    check2["clip"] = enrich_path_url(job, clip, "path", "url")
                probe = check2.get("probe")
                if isinstance(probe, dict):
                    probe2 = dict(probe)
                    for path_key in ["roi_reference_path", "roi_sample_path", "roi_annotated_frame_path"]:
                        path = str(probe2.get(path_key, "") or "").strip()
                        if not path:
                            continue
                        try:
                            p = Path(path)
                            if p.exists():
                                probe2[path_key.replace("_path", "_url")] = artifact_url(job, p.relative_to(job.job_dir))
                        except Exception:
                            pass
                    best_hit = probe2.get("best_hit")
                    if isinstance(best_hit, dict):
                        probe2["best_hit"] = convert_hit(best_hit)
                    check2["probe"] = probe2
                converted_checks.append(check2)
            discovery2["checks"] = converted_checks
            by_index = {
                int(check.get("index")): check
                for check in converted_checks
                if isinstance(check, dict) and check.get("index") is not None
            }
            for window_key in ["candidateWindow"]:
                window = discovery2.get(window_key)
                if not isinstance(window, dict):
                    continue
                window2 = dict(window)
                for check_key in ["preAppearanceCheck", "postAppearanceCheck"]:
                    nested = window2.get(check_key)
                    if isinstance(nested, dict):
                        idx = nested.get("index")
                        try:
                            window2[check_key] = by_index.get(int(idx), nested)
                        except Exception:
                            pass
                discovery2[window_key] = window2
        result["static_discovery"] = discovery2
        if isinstance(result.get("checks"), list) and isinstance(discovery2.get("checks"), list):
            result["checks"] = discovery2["checks"]
        if isinstance(result.get("candidateWindow"), dict) and isinstance(discovery2.get("candidateWindow"), dict):
            result["candidateWindow"] = discovery2["candidateWindow"]

    first_match = result.get("first_match")
    if isinstance(first_match, dict):
        result["first_match"] = convert_people(convert_hit(first_match))

    confirmed_object_hit = result.get("confirmed_object_hit")
    if isinstance(confirmed_object_hit, dict):
        result["confirmed_object_hit"] = convert_people(convert_hit(confirmed_object_hit))

    deep = result.get("deep")
    if isinstance(deep, dict):
        deep2 = dict(deep)
        deep2.pop("video_path", None)
        matches = deep2.get("matches") or []
        if isinstance(matches, list):
            deep2["matches"] = [
                convert_people(convert_hit(item, include_clip=False)) for item in matches if isinstance(item, dict)
            ]
        deep_first_match = deep2.get("first_match")
        if isinstance(deep_first_match, dict):
            deep2["first_match"] = convert_people(convert_hit(deep_first_match, include_clip=False))
        for key in ["annotated_video_path"]:
            path = str(deep2.get(key, "") or "").strip()
            if not path:
                continue
            try:
                p = Path(path)
                if p.exists():
                    url = artifact_url_for_openable_video_path(job, p)
                    if url:
                        deep2[key.replace("_path", "_url")] = url
            except Exception:
                continue
        result["deep"] = deep2

    person_track = result.get("person_track")
    if isinstance(person_track, dict):
        track2 = dict(person_track)
        for report_key in ["coarse_report", "refine_report"]:
            report = track2.get(report_key)
            if isinstance(report, dict):
                track2[report_key] = convert_report_paths(job, report)
        deep_track = track2.get("deep")
        if isinstance(deep_track, dict):
            deep_track2 = convert_report_paths(job, deep_track)
            matches = deep_track2.get("matches") or []
            if isinstance(matches, list):
                deep_track2["matches"] = [convert_people(convert_hit(item)) for item in matches if isinstance(item, dict)]
            for key in ["annotated_video_path", "video_path"]:
                path = str(deep_track2.get(key, "") or "").strip()
                if not path:
                    continue
                try:
                    p = Path(path)
                    if p.exists():
                        url = artifact_url_for_openable_video_path(job, p)
                        if url:
                            deep_track2[key.replace("_path", "_url")] = url
                except Exception:
                    continue
            track2["deep"] = deep_track2
        first_match_track = track2.get("first_match")
        if isinstance(first_match_track, dict):
            track2["first_match"] = convert_people(convert_hit(first_match_track))
        clip = track2.get("clip")
        if isinstance(clip, dict):
            track2["clip"] = enrich_path_url(job, clip, "path", "url")
        tracking_clip = track2.get("tracking_clip")
        if isinstance(tracking_clip, dict):
            track2["tracking_clip"] = enrich_path_url(job, tracking_clip, "path", "url")
        refs = track2.get("references") or []
        if isinstance(refs, list):
            refs2 = []
            for ref in refs:
                if not isinstance(ref, dict):
                    continue
                ref2 = dict(ref)
                path = str(ref2.get("path", "") or "").strip()
                if path:
                    try:
                        p = Path(path)
                        if p.exists():
                            ref2["url"] = artifact_url(job, p.relative_to(job.job_dir))
                    except Exception:
                        pass
                refs2.append(ref2)
            track2["references"] = refs2
        result["person_track"] = track2

    report_artifacts = build_report_artifacts(job, result)
    if report_artifacts:
        result["report_artifacts"] = report_artifacts

    return result
