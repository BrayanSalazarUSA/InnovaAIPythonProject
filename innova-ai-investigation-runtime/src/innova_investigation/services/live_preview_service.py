from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable

import cv2


def make_live_preview_callback(output_path: Path, *, min_interval_seconds: float = 0.75) -> Callable[[Any], None]:
    """Create a throttled callback that stores the latest analysis frame.

    Deep Search and Person Tracking can call this with frames while they work.
    The callback overwrites a single JPEG instead of creating a stream or many
    files, keeping the user informed with minimal runtime overhead.
    """

    output_path.parent.mkdir(parents=True, exist_ok=True)
    last_write = {"at": 0.0}

    def write_preview(frame: Any) -> None:
        now = time.monotonic()
        if now - last_write["at"] < min_interval_seconds:
            return
        try:
            cv2.imwrite(str(output_path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82])
            last_write["at"] = now
        except Exception:
            # Preview updates should never fail the actual investigation.
            pass

    return write_preview

