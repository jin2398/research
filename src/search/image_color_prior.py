"""Color evidence from the uploaded photo, with downweighted background pixels."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from .review_dataset import file_hash

DESCRIPTOR_SIZE = 12 * 6 + 8 + 8
SAMPLE_SIZE = (64, 64)


def describe_color(image: Image.Image) -> NDArray[np.float32]:
    """Summarize foreground hue, brightness and saturation into fixed bins."""
    with image.resize(SAMPLE_SIZE, Image.Resampling.BILINEAR) as resized:
        with resized.convert("RGB") as rgb, resized.convert("HSV") as hsv:
            pixels = np.asarray(rgb, dtype="float32") / 255
            color = np.asarray(hsv, dtype="int32")
    # Estimate the backdrop from corner patches. Retain a little weight even
    # for backdrop-like pixels so pale garments and edge-to-edge photos work.
    corners = np.concatenate([pixels[y:y+8, x:x+8].reshape(-1, 3)
                              for y in (0, 56) for x in (0, 56)])
    backdrop = np.median(corners, axis=0)
    distance = np.max(np.abs(pixels - backdrop), axis=-1)
    coordinates = np.linspace(-1, 1, SAMPLE_SIZE[0], dtype="float32")
    center = np.exp(-1.25 * (coordinates[:, None] ** 2 + coordinates[None, :] ** 2))
    weights = (.12 + .88 * np.clip(distance / .25, 0, 1)) * center
    hue, saturation, brightness = color.transpose(2, 0, 1)
    # Limit hue's influence on pixels that are nearly achromatic.
    hue_weights = weights * np.clip(saturation / 96, 0, 1)

    def histogram(bins: NDArray, attention: NDArray, size: int) -> NDArray:
        counts = np.bincount(bins.ravel(), weights=attention.ravel(), minlength=size)
        return np.sqrt(counts / max(1e-8, counts.sum()))

    hue_value = (hue * 12 // 256) * 6 + brightness * 6 // 256
    return np.concatenate((histogram(hue_value, hue_weights, 72),
                           histogram(brightness * 8 // 256, weights, 8),
                           histogram(saturation * 8 // 256, weights, 8))).astype("float32")


class ImageColorPrior:
    def __init__(self, colors: list[str], coefficients: NDArray, bias: NDArray, products: list[dict]):
        if (coefficients.shape != (DESCRIPTOR_SIZE, len(colors)) or bias.shape != (len(colors),)
                or not np.isfinite(coefficients).all() or not np.isfinite(bias).all()):
            raise ValueError("Invalid image color prior")
        self.coefficients = coefficients
        self.bias = bias
        color_index = {color: i for i, color in enumerate(colors)}
        self.product_colors = np.array([color_index[p["color"]] for p in products], dtype="int64")

    def candidate_scores(self, descriptor: NDArray, positions: NDArray) -> NDArray:
        evidence = descriptor @ self.coefficients + self.bias
        return np.clip(evidence[self.product_colors[positions]], 0, 1)

    @classmethod
    def load(cls, path: Path, products: list[dict], metadata: Path) -> ImageColorPrior:
        manifest = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if manifest["model_sha256"] != file_hash(path) or manifest["metadata_sha256"] != file_hash(metadata):
            raise ValueError("Color prior provenance does not match the catalog")
        with np.load(path, allow_pickle=False) as stored:
            return cls(manifest["colors"], stored["coefficients"], stored["bias"], products)
