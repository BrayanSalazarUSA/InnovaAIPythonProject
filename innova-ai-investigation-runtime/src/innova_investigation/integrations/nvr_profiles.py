from __future__ import annotations

import json
from typing import Any

import requests

from .. import config as runtime_config


def load_nvr_profiles() -> list[dict[str, Any]]:
    try:
        if not runtime_config.NVR_PROFILES_PATH.exists():
            return []
        payload = json.loads(runtime_config.NVR_PROFILES_PATH.read_text(encoding="utf-8"))
        profiles = payload.get("profiles", [])
        if isinstance(profiles, list):
            return [p for p in profiles if isinstance(p, dict)]
        return []
    except Exception:
        return []


def pick_profile(
    *,
    profiles: list[dict[str, Any]],
    nvr_name: str,
    host: str,
    vendor: str,
    http_port: int,
    sdk_port: int,
) -> dict[str, Any] | None:
    def norm(s: Any) -> str:
        return str(s or "").strip().lower()

    target_vendor = norm(vendor)
    target_name = str(nvr_name or "").strip()
    target_host = norm(host)

    if target_name:
        for profile in profiles:
            if str(profile.get("name", "")).strip() == target_name:
                return profile

    for profile in profiles:
        if target_vendor and norm(profile.get("vendor")) != target_vendor:
            continue
        if target_host and norm(profile.get("host")) != target_host:
            continue
        if http_port and int(profile.get("http_port") or 0) != int(http_port):
            continue
        if sdk_port and int(profile.get("sdk_port") or 0) != int(sdk_port):
            continue
        return profile

    for profile in profiles:
        if target_vendor and norm(profile.get("vendor")) != target_vendor:
            continue
        if target_host and norm(profile.get("host")) != target_host:
            continue
        return profile

    return None


def load_backend_nvr_profile(nvr_id: str | int | None) -> dict[str, Any] | None:
    raw_id = str(nvr_id or "").strip()
    if not raw_id:
        return None

    try:
        response = requests.get(
            f"{runtime_config.BACKEND_API_BASE_URL}/nvrs/{raw_id}/investigation-profile",
            timeout=5,
        )
        if response.status_code == 404:
            return None
        response.raise_for_status()
        payload = response.json()
        return payload if isinstance(payload, dict) else None
    except Exception:
        return None


def load_backend_nvr_profile_by_hint(
    *,
    nvr_name: str,
    property_id: str | int | None,
    property_name: str,
    host: str,
) -> dict[str, Any] | None:
    def norm(value: Any) -> str:
        return str(value or "").strip().lower()

    target_name = norm(nvr_name)
    target_property_id = str(property_id or "").strip()
    target_property_name = norm(property_name)
    target_host = norm(host)

    if not any((target_name, target_property_id, target_property_name, target_host)):
        return None

    try:
        response = requests.get(f"{runtime_config.BACKEND_API_BASE_URL}/nvrs", timeout=5)
        response.raise_for_status()
        payload = response.json()
    except Exception:
        return None

    nvrs = payload if isinstance(payload, list) else []
    best_id: Any = None
    for item in nvrs:
        if not isinstance(item, dict):
            continue
        item_id = item.get("id")
        item_property = item.get("property") if isinstance(item.get("property"), dict) else {}
        item_property_id = str(item.get("propertyId") or item_property.get("id") or "").strip()
        item_property_name = norm(item.get("propertyName") or item_property.get("name"))
        item_name = norm(item.get("name"))
        item_host = norm(item.get("host"))

        if target_host and item_host == target_host:
            best_id = item_id
            break
        if target_name and item_name == target_name:
            best_id = item_id
            break
        if target_property_id and item_property_id == target_property_id and (target_name in item_name or item_name in target_property_name):
            best_id = item_id
            break
        if target_property_name and item_property_name == target_property_name and (target_name in item_name or item_name in target_property_name):
            best_id = item_id
            break

    return load_backend_nvr_profile(best_id)

