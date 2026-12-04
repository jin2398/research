"""Decode once to validate an upload, then preserve its original bytes.

CLIP's existing processor handles RGB conversion and resizing. Re-encoding the
full-resolution photo as JPEG here adds latency and changes the input pixels.
"""
from __future__ import annotations

import io
import tempfile
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError


class UploadTooLarge(ValueError):
    pass


@dataclass
class SearchUploadPhoto:
    pixels: Image.Image | None
    vector: Any = None
    descriptor: Any = None

    def describe(self, describe):
        if self.descriptor is None:
            self.descriptor = describe(self.pixels)
        return self.descriptor

    def close(self):
        if self.pixels is not None:
            self.pixels.close()


class SearchUploadCache:
    """Cache features for identical validated uploads without retaining photos."""

    def __init__(self, capacity: int):
        from .clip_faiss import QueryVectorCache

        if capacity < 1:
            raise ValueError("The upload cache capacity must be positive")
        self.vectors = QueryVectorCache(capacity)
        self.descriptors = QueryVectorCache(capacity)

    def prepare(self, payload, decode, *, needs_color):
        key = sha256(payload).digest()
        vector = self.vectors.get(key)
        descriptor = self.descriptors.get(key) if needs_color else None
        pixels = decode(payload) if vector is None or (needs_color and descriptor is None) else None
        return key, SearchUploadPhoto(pixels, vector, descriptor)

    def store(self, key, photo):
        if photo.vector is not None:
            self.vectors.store(key, photo.vector)
        if photo.descriptor is not None:
            self.descriptors.store(key, photo.descriptor)


def decode_image_upload(payload: bytes, max_bytes: int = 10 * 1024 * 1024) -> Image.Image:
    """Validate and decode once; caller owns the returned RGB image."""
    if len(payload) > max_bytes:
        raise UploadTooLarge("이미지는 10MB 이하여야 합니다.")
    source = None
    try:
        source = Image.open(io.BytesIO(payload))
        if source.mode == "RGB":
            source.load()
            image, source = source, None
            return image
        return source.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ValueError("올바른 이미지 파일(JPEG/PNG/WEBP)이 아닙니다.") from exc
    finally:
        if source is not None:
            source.close()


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
