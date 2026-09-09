from __future__ import annotations

import base64
from typing import Any

from fastapi import HTTPException

from .. import config as runtime_config
from ..bridges.dahua import (
    DahuaBridgeSettings,
    DahuaRemoteBridgeSettings,
    fetch_snapshot_bytes_via_http,
    fetch_snapshot_bytes_via_rtsp as fetch_dahua_snapshot_bytes_via_rtsp,
    find_dahua_sdk_root,
    list_channels as list_dahua_channels,
)
from ..bridges.hikvision import (
    fetch_snapshot_bytes_via_isapi,
    fetch_snapshot_bytes_via_rtsp as fetch_hikvision_snapshot_bytes_via_rtsp,
    list_channels_with_status_via_isapi,
)
from ..bridges.uniview import (
    fetch_snapshot_bytes_via_lapi as fetch_uniview_snapshot_bytes_via_lapi,
    fetch_snapshot_bytes_via_rtsp as fetch_uniview_snapshot_bytes_via_rtsp,
    list_channels as list_uniview_channels,
)
from ..core.vendor import normalize_vendor
from ..integrations.nvr_profiles import load_backend_nvr_profile, load_nvr_profiles, pick_profile
from ..schemas.requests import BridgeNvrRequest, BridgeSnapshotRequest


def resolve_runtime_nvr_payload(payload: BridgeNvrRequest) -> dict[str, Any]:
    resolved_vendor = str(payload.vendor or "").strip()
    resolved_host = str(payload.host or "").strip()
    resolved_http_port = int(payload.httpPort or 0) or 80
    resolved_sdk_port = int(payload.sdkPort or 0) or 8000
    resolved_rtsp_port = int(payload.rtspPort or 0) or 554
    resolved_nvr_name = str(payload.nvrName or "").strip()
    resolved_username = str(payload.username or "").strip()
    resolved_password = payload.password or ""
    resolved_bridge_host = str(payload.bridgeHost or "").strip()
    resolved_bridge_user = str(payload.bridgeUser or "").strip()
    resolved_bridge_sdk_path = str(payload.bridgeSdkPath or "").strip()

    backend_profile = load_backend_nvr_profile(payload.nvrId)
    if backend_profile:
        resolved_vendor = str(backend_profile.get("brand") or resolved_vendor or "").strip()
        resolved_host = str(backend_profile.get("host") or resolved_host or "").strip()
        resolved_http_port = int(backend_profile.get("httpPort") or resolved_http_port or 80)
        resolved_sdk_port = int(backend_profile.get("sdkPort") or resolved_sdk_port or 8000)
        resolved_rtsp_port = int(backend_profile.get("rtspPort") or resolved_rtsp_port or 554)
        resolved_nvr_name = str(backend_profile.get("name") or resolved_nvr_name or "").strip()
        resolved_username = str(backend_profile.get("username") or resolved_username or "").strip()
        resolved_password = str(backend_profile.get("password") or resolved_password or "")
        resolved_bridge_host = str(backend_profile.get("bridgeHost") or resolved_bridge_host or "").strip()
        resolved_bridge_user = str(backend_profile.get("bridgeSshUser") or resolved_bridge_user or "").strip()
        resolved_bridge_sdk_path = str(backend_profile.get("bridgeSdkPath") or resolved_bridge_sdk_path or "").strip()

    if not resolved_password:
        profiles = load_nvr_profiles()
        profile = pick_profile(
            profiles=profiles,
            nvr_name=resolved_nvr_name,
            host=resolved_host,
            vendor=resolved_vendor,
            http_port=resolved_http_port,
            sdk_port=resolved_sdk_port,
        )
        if profile:
            resolved_password = str(profile.get("password") or resolved_password or "")
            resolved_username = str(profile.get("username") or resolved_username or "").strip()

    if not resolved_host:
        raise HTTPException(status_code=400, detail="El bridge necesita host del NVR.")
    if not resolved_username or not resolved_password:
        raise HTTPException(status_code=400, detail="El bridge necesita usuario y contraseña válidos.")

    return {
        "vendor": normalize_vendor(resolved_vendor),
        "host": resolved_host,
        "httpPort": resolved_http_port,
        "sdkPort": resolved_sdk_port,
        "rtspPort": resolved_rtsp_port,
        "nvrName": resolved_nvr_name,
        "username": resolved_username,
        "password": resolved_password,
        "bridgeHost": resolved_bridge_host or runtime_config.REMOTE_BRIDGE_HOST,
        "bridgeUser": resolved_bridge_user or runtime_config.REMOTE_BRIDGE_USER,
        "bridgeSdkPath": resolved_bridge_sdk_path,
    }


def bridge_camera_payload(channel: dict[str, Any]) -> dict[str, Any]:
    channel_number = int(channel.get("id") or 0)
    return {
        "channelNumber": channel_number,
        "channelCode": str(channel.get("sdk_channel") if channel.get("sdk_channel") is not None else channel.get("id") or ""),
        "name": str(channel.get("name") or f"Canal {channel_number}"),
        "vendor": str(channel.get("vendor") or ""),
        "online": bool(channel.get("online")),
        "statusLabel": str(channel.get("status_label") or "Sin dato"),
        "ipAddress": str(channel.get("ip_address") or "-"),
        "streamMainPath": f"/stream/main/{channel_number}" if channel_number > 0 else "",
        "streamSubPath": f"/stream/sub/{channel_number}" if channel_number > 0 else "",
        "snapshotPath": f"/snapshot/{channel_number}" if channel_number > 0 else "",
    }


def discover_cameras(payload: BridgeNvrRequest) -> dict[str, Any]:
    resolved = resolve_runtime_nvr_payload(payload)
    vendor = resolved["vendor"]

    if vendor == "hikvision":
        channels = list_channels_with_status_via_isapi(
            host=resolved["host"],
            port=int(resolved["httpPort"]),
            username=resolved["username"],
            password=resolved["password"],
            timeout_seconds=12,
        )
    elif vendor == "uniview":
        channels = list_uniview_channels(
            host=resolved["host"],
            http_port=int(resolved["httpPort"]),
            rtsp_port=int(resolved["rtspPort"]),
            username=resolved["username"],
            password=resolved["password"],
            timeout_seconds=5,
        )
    elif vendor == "dahua":
        bridge = DahuaRemoteBridgeSettings(
            ssh_host=resolved["bridgeHost"],
            ssh_user=resolved["bridgeUser"],
            remote_sdk_dir=resolved["bridgeSdkPath"] or runtime_config.DAHUA_REMOTE_SDK_DIR,
        )
        dahua_settings: DahuaBridgeSettings | None = None
        try:
            dahua_settings = DahuaBridgeSettings(sdk_root=find_dahua_sdk_root())
        except Exception:
            dahua_settings = None
        channels = list_dahua_channels(
            settings=dahua_settings,
            host=resolved["host"],
            sdk_port=int(resolved["sdkPort"]),
            http_port=int(resolved["httpPort"]),
            username=resolved["username"],
            password=resolved["password"],
            bridge=bridge,
        )
    else:
        raise HTTPException(status_code=400, detail=f"Vendor no soportado: {vendor}")

    return {
        "ok": True,
        "vendor": vendor,
        "count": len(channels),
        "cameras": [bridge_camera_payload(channel) for channel in channels],
    }


def fetch_snapshot_once(
    *,
    vendor: str,
    host: str,
    http_port: int,
    rtsp_port: int,
    username: str,
    password: str,
    logical_channel: int,
    stream_variant: str,
    timeout_seconds: int,
    strategy_type: str,
) -> bytes:
    normalized_vendor = normalize_vendor(vendor)
    if normalized_vendor == "hikvision":
        if strategy_type == "rtsp":
            return fetch_hikvision_snapshot_bytes_via_rtsp(
                host=host,
                rtsp_port=rtsp_port,
                username=username,
                password=password,
                logical_channel=logical_channel,
                stream_variant=stream_variant,
                timeout_seconds=timeout_seconds,
            )
        if strategy_type == "rtsp-udp":
            return fetch_hikvision_snapshot_bytes_via_rtsp(
                host=host,
                rtsp_port=rtsp_port,
                username=username,
                password=password,
                logical_channel=logical_channel,
                stream_variant=stream_variant,
                transport="udp",
                timeout_seconds=timeout_seconds,
            )
        return fetch_snapshot_bytes_via_isapi(
            host=host,
            port=http_port,
            username=username,
            password=password,
            logical_channel=logical_channel,
            stream_variant=stream_variant,
            timeout_seconds=timeout_seconds,
        )

    if normalized_vendor == "uniview":
        if strategy_type == "rtsp":
            return fetch_uniview_snapshot_bytes_via_rtsp(
                host=host,
                rtsp_port=rtsp_port,
                username=username,
                password=password,
                logical_channel=logical_channel,
                stream_variant=stream_variant,
                timeout_seconds=timeout_seconds,
            )
        if strategy_type == "rtsp-udp":
            return fetch_uniview_snapshot_bytes_via_rtsp(
                host=host,
                rtsp_port=rtsp_port,
                username=username,
                password=password,
                logical_channel=logical_channel,
                stream_variant=stream_variant,
                transport="udp",
                timeout_seconds=timeout_seconds,
            )
        return fetch_uniview_snapshot_bytes_via_lapi(
            host=host,
            http_port=http_port,
            username=username,
            password=password,
            logical_channel=logical_channel,
            stream_variant=stream_variant,
            timeout_seconds=timeout_seconds,
        )

    if strategy_type == "rtsp":
        return fetch_dahua_snapshot_bytes_via_rtsp(
            host=host,
            rtsp_port=rtsp_port,
            username=username,
            password=password,
            channel=logical_channel,
            timeout_seconds=timeout_seconds,
        )
    return fetch_snapshot_bytes_via_http(
        host=host,
        http_port=http_port,
        username=username,
        password=password,
        channel=logical_channel,
        timeout_seconds=timeout_seconds,
    )


def snapshot_strategies(vendor: str, deep: bool, stream_variant: str, timeout_seconds: int) -> list[dict[str, Any]]:
    normalized_vendor = normalize_vendor(vendor)
    if not deep:
        return [{
            "label": f"{normalized_vendor} direct {stream_variant}",
            "streamVariant": stream_variant,
            "timeoutSeconds": min(max(4, timeout_seconds), 8) if normalized_vendor == "hikvision" else timeout_seconds,
            "strategyType": "isapi" if normalized_vendor == "hikvision" else "lapi" if normalized_vendor == "uniview" else "http",
        }]

    if normalized_vendor == "hikvision":
        return [
            {"label": "ISAPI substream", "streamVariant": "sub", "timeoutSeconds": 5, "strategyType": "isapi"},
            {"label": "ISAPI mainstream", "streamVariant": "main", "timeoutSeconds": 7, "strategyType": "isapi"},
            {"label": "ISAPI mainstream retry", "streamVariant": "main", "timeoutSeconds": 10, "strategyType": "isapi"},
            {"label": "RTSP substream", "streamVariant": "sub", "timeoutSeconds": 18, "strategyType": "rtsp"},
            {"label": "RTSP mainstream", "streamVariant": "main", "timeoutSeconds": 25, "strategyType": "rtsp"},
            {"label": "RTSP UDP substream", "streamVariant": "sub", "timeoutSeconds": 18, "strategyType": "rtsp-udp"},
            {"label": "RTSP UDP mainstream", "streamVariant": "main", "timeoutSeconds": 25, "strategyType": "rtsp-udp"},
            {"label": "RTSP mainstream final", "streamVariant": "main", "timeoutSeconds": 35, "strategyType": "rtsp"},
        ]

    if normalized_vendor == "uniview":
        return [
            {"label": "LAPI substream snapshot", "streamVariant": "sub", "timeoutSeconds": 8, "strategyType": "lapi"},
            {"label": "LAPI mainstream snapshot", "streamVariant": "main", "timeoutSeconds": 10, "strategyType": "lapi"},
            {"label": "RTSP substream snapshot", "streamVariant": "sub", "timeoutSeconds": 18, "strategyType": "rtsp"},
            {"label": "RTSP mainstream snapshot", "streamVariant": "main", "timeoutSeconds": 25, "strategyType": "rtsp"},
            {"label": "RTSP UDP substream snapshot", "streamVariant": "sub", "timeoutSeconds": 18, "strategyType": "rtsp-udp"},
            {"label": "RTSP UDP mainstream snapshot", "streamVariant": "main", "timeoutSeconds": 25, "strategyType": "rtsp-udp"},
        ]

    return [
        {"label": "HTTP snapshot", "streamVariant": stream_variant, "timeoutSeconds": 12, "strategyType": "http"},
        {"label": "RTSP snapshot", "streamVariant": stream_variant, "timeoutSeconds": 18, "strategyType": "rtsp"},
        {"label": "HTTP snapshot extended", "streamVariant": stream_variant, "timeoutSeconds": 28, "strategyType": "http"},
        {"label": "RTSP snapshot final", "streamVariant": stream_variant, "timeoutSeconds": 35, "strategyType": "rtsp"},
    ]


def is_terminal_snapshot_error(message: str) -> bool:
    normalized = str(message or "").lower()
    terminal_fragments = (
        "401",
        "unauthorized",
        "403",
        "forbidden",
        "404",
        "not found",
        "405",
        "method not allowed",
        "400",
        "bad request",
    )
    return any(fragment in normalized for fragment in terminal_fragments)


def fetch_snapshot(payload: BridgeSnapshotRequest) -> dict[str, Any]:
    if int(payload.logicalChannel or 0) <= 0:
        raise HTTPException(status_code=400, detail="El canal lógico es inválido.")

    resolved = resolve_runtime_nvr_payload(payload)
    strategies = snapshot_strategies(
        resolved["vendor"],
        bool(payload.deep),
        str(payload.streamVariant or "sub").strip().lower() or "sub",
        int(payload.timeoutSeconds or 12),
    )

    attempts: list[str] = []
    for strategy in strategies:
        label = str(strategy["label"])
        try:
            snapshot_bytes = fetch_snapshot_once(
                vendor=resolved["vendor"],
                host=resolved["host"],
                http_port=int(resolved["httpPort"]),
                rtsp_port=int(resolved["rtspPort"]),
                username=resolved["username"],
                password=resolved["password"],
                logical_channel=int(payload.logicalChannel),
                stream_variant=str(strategy["streamVariant"]),
                timeout_seconds=int(strategy["timeoutSeconds"]),
                strategy_type=str(strategy["strategyType"]),
            )
            attempts.append(f"{label}: ok ({len(snapshot_bytes)} bytes)")
            return {
                "ok": True,
                "vendor": resolved["vendor"],
                "strategy": label,
                "attempts": " | ".join(attempts),
                "message": f"Snapshot actualizado usando {label}.",
                "imageBase64": base64.b64encode(snapshot_bytes).decode("ascii"),
                "sizeBytes": len(snapshot_bytes),
            }
        except Exception as exc:
            error_text = str(exc)
            attempts.append(f"{label}: {error_text}")
            if normalize_vendor(resolved["vendor"]) == "hikvision":
                is_rtsp_strategy = str(strategy.get("strategyType") or "").lower().startswith("rtsp")
                if is_terminal_snapshot_error(error_text) and is_rtsp_strategy:
                    break

    raise HTTPException(
        status_code=502,
        detail={
            "message": "No pudimos refrescar la imagen de la cámara después de múltiples intentos.",
            "error": " | ".join(attempts),
        },
    )

