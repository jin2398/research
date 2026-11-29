"""Decode once to validate an upload, then preserve its original bytes.

CLIP's existing processor handles RGB conversion and resizing. Re-encoding the
full-resolution photo as JPEG here adds latency and changes the input pixels.
"""
from __future__ import annotations

import io
import tempfile
from pathlib import Path

from PIL import Image, UnidentifiedImageError


class UploadTooLarge(ValueError):
    pass


def decode_image_upload(payload: bytes, max_bytes: int = 10 * 1024 * 1024) -> Image.Image:
    """Validate and decode once; caller owns the returned RGB image."""
    if len(payload) > max_bytes:
        raise UploadTooLarge("이미지는 10MB 이하여야 합니다.")
    try:
        with Image.open(io.BytesIO(payload)) as image:
            return image.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError("올바른 이미지 파일(JPEG/PNG/WEBP)이 아닙니다.") from exc


def save_image_upload(payload: bytes, max_bytes: int = 10 * 1024 * 1024) -> Path:
    if len(payload) > max_bytes:
        raise UploadTooLarge("이미지는 10MB 이하여야 합니다.")
    path = None
    try:
        with Image.open(io.BytesIO(payload)) as image:
            image.load()
        with tempfile.NamedTemporaryFile(suffix=".img", delete=False) as output:
            path = Path(output.name)
            output.write(payload)
        return path
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        if path is not None:
            path.unlink(missing_ok=True)
        raise ValueError("올바른 이미지 파일(JPEG/PNG/WEBP)이 아닙니다.") from exc
