from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from .. import config as runtime_config
from ..bridges.dahua import (
    DahuaBridgeSettings,
    DahuaRemoteBridgeSettings,
    download_clip_via_bridge_dahua,
    download_clip_via_sdk,
    find_dahua_sdk_root,
)
from ..bridges.hikvision import (
    HikvisionBridgeSettings,
    download_clip_via_bridge,
    download_clip_via_local_sdk,
)
from ..integrations.dahua_playback import resolve_dahua_playback_sdk_channel as _resolve_dahua_playback_sdk_channel

def _build_investigation_bridge(vendor: str, downloads_dir: Path) -> HikvisionBridgeSettings | DahuaRemoteBridgeSettings:
    key_path = runtime_config.SSH_KEY_PATH
    if vendor == "hikvision":
        return HikvisionBridgeSettings(
            ssh_host=runtime_config.REMOTE_BRIDGE_HOST,
            ssh_user=runtime_config.REMOTE_BRIDGE_USER,
            ssh_key_path=key_path,
            local_download_dir=downloads_dir,
        )
    return DahuaRemoteBridgeSettings(
        ssh_host=runtime_config.REMOTE_BRIDGE_HOST,
        ssh_user=runtime_config.REMOTE_BRIDGE_USER,
        ssh_key_path=key_path,
    )


def _should_use_local_dahua_sdk() -> bool:
    return runtime_config.DAHUA_DOWNLOAD_MODE in {"auto", "local", "mac", "macos"}


def _should_use_remote_dahua_bridge() -> bool:
    return runtime_config.DAHUA_DOWNLOAD_MODE in {"auto", "remote", "bridge", "ssh"}


def _should_use_local_hikvision_sdk() -> bool:
    mode = runtime_config.HIKVISION_DOWNLOAD_MODE
    if mode in {"local", "direct", "linux"}:
        return True
    if mode == "auto":
        return sys.platform.startswith("linux")
    return False


def _should_use_remote_hikvision_bridge() -> bool:
    mode = runtime_config.HIKVISION_DOWNLOAD_MODE
    if mode in {"auto", "remote", "bridge", "ssh"}:
        return True
    return False


def _download_dahua_clip_local(
    *,
    host: str,
    sdk_port: int,
    username: str,
    password: str,
    logical_channel: int,
    start_dt: datetime,
    end_dt: datetime,
    local_target_dir: Path,
    playback_sdk_channel: int | None = None,
    channel_resolution: dict[str, Any] | None = None,
    progress_callback: Any | None = None,
) -> dict[str, Any]:
    settings = DahuaBridgeSettings(sdk_root=find_dahua_sdk_root())
    primary_channel = max(0, int(playback_sdk_channel)) if playback_sdk_channel is not None else max(0, int(logical_channel) - 1)
    try:
        if progress_callback is not None:
            resolution_source = str((channel_resolution or {}).get("source") or "default_zero_based")
            progress_callback(
                "local_dahua_sdk",
                f"Descargando clip Dahua localmente con NetSDK Java Mac canal SDK {primary_channel} ({resolution_source}).",
            )
        result = download_clip_via_sdk(
            settings=settings,
            host=host,
            sdk_port=int(sdk_port),
            username=username,
            password=password,
            channel=primary_channel,
            start_dt=start_dt,
            end_dt=end_dt,
            local_target_dir=local_target_dir,
        )
        result["channel_resolution"] = channel_resolution or {}
        return result
    except Exception as exc:
        msg = str(exc)
        if "2147483650" not in msg and "0x80000002" not in msg:
            raise
        fallback_channel = int(logical_channel)
        if progress_callback is not None:
            progress_callback(
                "local_dahua_sdk",
                f"Reintentando Dahua local con canal alterno {fallback_channel} (mapeo 1-based).",
            )
        return download_clip_via_sdk(
            settings=settings,
            host=host,
            sdk_port=int(sdk_port),
            username=username,
            password=password,
            channel=fallback_channel,
            start_dt=start_dt,
            end_dt=end_dt,
            local_target_dir=local_target_dir,
        )


def _download_dahua_clip_remote(
    *,
    bridge: DahuaRemoteBridgeSettings,
    host: str,
    sdk_port: int,
    username: str,
    password: str,
    logical_channel: int,
    start_dt: datetime,
    end_dt: datetime,
    local_target_dir: Path,
    playback_sdk_channel: int | None = None,
    channel_resolution: dict[str, Any] | None = None,
    progress_callback: Any | None = None,
) -> dict[str, Any]:
    primary_channel = max(0, int(playback_sdk_channel)) if playback_sdk_channel is not None else max(0, int(logical_channel) - 1)
    try:
        result = download_clip_via_bridge_dahua(
            bridge=bridge,
            host=host,
            sdk_port=int(sdk_port),
            username=username,
            password=password,
            sdk_channel=primary_channel,
            start_dt=start_dt,
            end_dt=end_dt,
            local_target_dir=local_target_dir,
            progress_callback=progress_callback,
        )
        result["channel_resolution"] = channel_resolution or {}
        return result
    except Exception as exc:
        msg = str(exc)
        if "2147483650" not in msg and "0x80000002" not in msg:
            raise
        fallback_channel = int(logical_channel)
        if progress_callback is not None:
            progress_callback(
                "server_download",
                f"Reintentando Dahua NetSDK con canal alterno {fallback_channel} (mapeo 1-based).",
            )
        return download_clip_via_bridge_dahua(
            bridge=bridge,
            host=host,
            sdk_port=int(sdk_port),
            username=username,
            password=password,
            sdk_channel=fallback_channel,
            start_dt=start_dt,
            end_dt=end_dt,
            local_target_dir=local_target_dir,
            progress_callback=progress_callback,
        )


def _download_dahua_investigation_clip(
    *,
    bridge: DahuaRemoteBridgeSettings | None,
    host: str,
    sdk_port: int,
    username: str,
    password: str,
    logical_channel: int,
    start_dt: datetime,
    end_dt: datetime,
    local_target_dir: Path,
    nvr_id: str | int | None = None,
    nvr_name: str = "",
    camera_id: str | int | None = None,
    camera_name: str = "",
    progress_callback: Any | None = None,
) -> dict[str, Any]:
    playback_sdk_channel, channel_resolution = _resolve_dahua_playback_sdk_channel(
        host=host,
        nvr_id=nvr_id,
        nvr_name=nvr_name,
        camera_id=camera_id,
        camera_name=camera_name,
        logical_channel=logical_channel,
    )
    local_error: Exception | None = None
    if _should_use_local_dahua_sdk():
        try:
            return _download_dahua_clip_local(
                host=host,
                sdk_port=sdk_port,
                username=username,
                password=password,
                logical_channel=logical_channel,
                playback_sdk_channel=playback_sdk_channel,
                channel_resolution=channel_resolution,
                start_dt=start_dt,
                end_dt=end_dt,
                local_target_dir=local_target_dir,
                progress_callback=progress_callback,
            )
        except Exception as exc:
            local_error = exc
            if runtime_config.DAHUA_DOWNLOAD_MODE in {"local", "mac", "macos"}:
                raise
            if progress_callback is not None:
                progress_callback(
                    "local_dahua_sdk",
                    f"Dahua local no disponible ({exc}). Intentando bridge remoto.",
                )

    if _should_use_remote_dahua_bridge() and bridge is not None:
        try:
            return _download_dahua_clip_remote(
                bridge=bridge,
                host=host,
                sdk_port=sdk_port,
                username=username,
                password=password,
                logical_channel=logical_channel,
                playback_sdk_channel=playback_sdk_channel,
                channel_resolution=channel_resolution,
                start_dt=start_dt,
                end_dt=end_dt,
                local_target_dir=local_target_dir,
                progress_callback=progress_callback,
            )
        except Exception:
            if local_error is not None:
                raise RuntimeError(
                    f"Dahua local falló ({local_error}) y el bridge remoto también falló."
                ) from local_error
            raise

    if local_error is not None:
        raise RuntimeError(f"Dahua local falló y el bridge remoto está deshabilitado: {local_error}") from local_error
    raise RuntimeError(
        "Modo Dahua inválido. Usa INNOVA_DAHUA_DOWNLOAD_MODE=auto, local o remote."
    )


def _download_investigation_clip(
    *,
    vendor: str,
    bridge: HikvisionBridgeSettings | DahuaRemoteBridgeSettings,
    host: str,
    sdk_port: int,
    username: str,
    password: str,
    logical_channel: int,
    start_dt: datetime,
    end_dt: datetime,
    local_target_dir: Path,
    nvr_id: str | int | None = None,
    nvr_name: str = "",
    camera_id: str | int | None = None,
    camera_name: str = "",
    progress_callback: Any | None = None,
) -> dict[str, Any]:
    if vendor == "hikvision":
        local_error: Exception | None = None
        if _should_use_local_hikvision_sdk():
            try:
                return download_clip_via_local_sdk(
                    host=host,
                    sdk_port=int(sdk_port),
                    username=username,
                    password=password,
                    logical_channel=int(logical_channel),
                    start_dt=start_dt,
                    end_dt=end_dt,
                    local_target_dir=local_target_dir,
                    sdk_root=runtime_config.HIKVISION_LOCAL_SDK_DIR,
                    normalize_for_review=False,
                    progress_callback=progress_callback,
                )
            except Exception as exc:
                local_error = exc
                if runtime_config.HIKVISION_DOWNLOAD_MODE in {"local", "direct", "linux"}:
                    raise
                if progress_callback is not None:
                    progress_callback(
                        "local_hikvision_sdk",
                        f"Hikvision local no disponible ({exc}). Intentando bridge remoto.",
                    )

        if _should_use_remote_hikvision_bridge():
            try:
                return download_clip_via_bridge(
                    bridge=bridge,  # type: ignore[arg-type]
                    host=host,
                    sdk_port=int(sdk_port),
                    username=username,
                    password=password,
                    logical_channel=int(logical_channel),
                    start_dt=start_dt,
                    end_dt=end_dt,
                    local_target_dir=local_target_dir,
                    normalize_for_review=False,
                    progress_callback=progress_callback,
                )
            except Exception:
                if local_error is not None:
                    raise RuntimeError(
                        f"Hikvision local fallo ({local_error}) y el bridge remoto tambien fallo."
                    ) from local_error
                raise

        if local_error is not None:
            raise RuntimeError(f"Hikvision local fallo y el bridge remoto esta deshabilitado: {local_error}") from local_error
        raise RuntimeError(
            "Modo Hikvision invalido. Usa INNOVA_HIKVISION_DOWNLOAD_MODE=auto, local o remote."
        )

    return _download_dahua_investigation_clip(
        bridge=bridge if isinstance(bridge, DahuaRemoteBridgeSettings) else None,
        host=host,
        sdk_port=sdk_port,
        username=username,
        password=password,
        logical_channel=logical_channel,
        start_dt=start_dt,
        end_dt=end_dt,
        local_target_dir=local_target_dir,
        nvr_id=nvr_id,
        nvr_name=nvr_name,
        camera_id=camera_id,
        camera_name=camera_name,
        progress_callback=progress_callback,
    )
