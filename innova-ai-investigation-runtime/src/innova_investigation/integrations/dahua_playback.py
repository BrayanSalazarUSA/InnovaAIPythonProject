from __future__ import annotations

import json
from typing import Any

from .. import config as runtime_config
from ..core.vendor import normalize_lookup_key


def load_dahua_playback_channel_map() -> list[dict[str, Any]]:
    try:
        if not runtime_config.DAHUA_PLAYBACK_CHANNEL_MAP_PATH.exists():
            return []
        payload = json.loads(runtime_config.DAHUA_PLAYBACK_CHANNEL_MAP_PATH.read_text(encoding="utf-8"))
    except Exception:
        return []
    entries = payload.get("mappings") if isinstance(payload, dict) else payload
    return [entry for entry in entries or [] if isinstance(entry, dict)]


def resolve_dahua_playback_sdk_channel(
    *,
    host: str,
    nvr_id: str | int | None,
    nvr_name: str,
    camera_id: str | int | None,
    camera_name: str,
    logical_channel: int,
) -> tuple[int, dict[str, Any]]:
    logical = max(1, int(logical_channel or 1))
    default_sdk_channel = max(0, logical - 1)
    target_host = normalize_lookup_key(host)
    target_nvr_id = normalize_lookup_key(nvr_id)
    target_nvr_name = normalize_lookup_key(nvr_name)
    target_camera_id = normalize_lookup_key(camera_id)
    target_camera_name = normalize_lookup_key(camera_name)

    for entry in load_dahua_playback_channel_map():
        if entry.get("enabled") is False:
            continue
        entry_host = normalize_lookup_key(entry.get("host"))
        entry_nvr_id = normalize_lookup_key(entry.get("nvrId") or entry.get("nvr_id"))
        entry_nvr_name = normalize_lookup_key(entry.get("nvrName") or entry.get("nvr_name"))
        entry_camera_id = normalize_lookup_key(entry.get("cameraId") or entry.get("camera_id"))
        entry_camera_name = normalize_lookup_key(entry.get("cameraName") or entry.get("camera_name"))
        entry_logical = int(entry.get("logicalChannel") or entry.get("logical_channel") or 0)

        nvr_matches = (
            bool(target_nvr_id and entry_nvr_id == target_nvr_id)
            or bool(target_host and entry_host == target_host)
            or bool(target_nvr_name and entry_nvr_name == target_nvr_name)
        )
        camera_matches = (
            bool(target_camera_id and entry_camera_id == target_camera_id)
            or bool(target_camera_name and entry_camera_name == target_camera_name)
            or bool(entry_logical and entry_logical == logical)
        )
        if not (nvr_matches and camera_matches):
            continue

        raw_sdk_channel = (
            entry.get("sdkPlaybackChannel")
            if entry.get("sdkPlaybackChannel") is not None
            else entry.get("sdk_channel")
            if entry.get("sdk_channel") is not None
            else entry.get("playbackChannel")
        )
        if raw_sdk_channel is None:
            continue
        sdk_channel = max(0, int(raw_sdk_channel))
        return sdk_channel, {
            "source": "dahua_playback_channel_map",
            "mapPath": str(runtime_config.DAHUA_PLAYBACK_CHANNEL_MAP_PATH),
            "logicalChannel": logical,
            "sdkPlaybackChannel": sdk_channel,
            "cameraId": str(camera_id or ""),
            "cameraName": str(camera_name or ""),
            "nvrId": str(nvr_id or ""),
            "nvrName": str(nvr_name or ""),
        }

    return default_sdk_channel, {
        "source": "default_zero_based",
        "logicalChannel": logical,
        "sdkPlaybackChannel": default_sdk_channel,
        "cameraId": str(camera_id or ""),
        "cameraName": str(camera_name or ""),
        "nvrId": str(nvr_id or ""),
        "nvrName": str(nvr_name or ""),
    }

