from __future__ import annotations

from typing import Any


def normalize_vendor(value: str) -> str:
    raw = str(value or "").strip().lower()
    if raw.startswith("hik"):
        return "hikvision"
    if raw.startswith("dah"):
        return "dahua"
    if raw.startswith("unv") or raw.startswith("uni") or "uniview" in raw or "uniarch" in raw:
        return "uniview"
    return raw or "hikvision"


def normalize_lookup_key(value: Any) -> str:
    return str(value or "").strip().lower()

