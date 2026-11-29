"""Small ridge attribute heads on frozen CLIP vectors; no query labels at inference.

Candidate metadata is known catalog information. Query attributes are predicted
from the photo vector. Heads are trained on separate product families only.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .review_dataset import file_hash

FIELDS = ("category_small", "color", "pattern")


class ImageAttributeRanker:
    def __init__(self, coefficients: NDArray, bias: NDArray, classes: dict[str, list[str]],
                 products: list[dict], weights: tuple[float, ...], candidate_count: int = 300):
        self.coefficients = np.asarray(coefficients, dtype="float32")
        self.bias = np.asarray(bias, dtype="float32")
        self.weights = tuple(weights)
        self.classes = classes
        self.candidate_count = candidate_count
        self.slices = {}
        self.product_codes = {}
        offset = 0
        for field in FIELDS:
            values = classes[field]
            self.slices[field] = slice(offset, offset + len(values))
            lookup = {name: i + offset for i, name in enumerate(values)}
            self.product_codes[field] = np.array([lookup[p[field]] for p in products], dtype="int64")
            offset += len(values)
        if (self.coefficients.ndim != 2 or self.coefficients.shape[1] != offset
                or self.bias.shape != (offset,) or len(weights) != 3
                or not np.isfinite(self.coefficients).all() or not np.isfinite(self.bias).all()
                or any(not np.isfinite(w) or w < 0 for w in weights)):
            raise ValueError("Invalid attribute head dimensions or weights")

    def predict(self, vectors: NDArray) -> NDArray:
        return vectors @ self.coefficients + self.bias

    def rerank(self, vector: NDArray, positions: NDArray, cosine: NDArray,
               weights: tuple[float, ...] | None = None) -> tuple[NDArray, NDArray]:
        weights = self.weights if weights is None else weights
        if len(positions) != len(cosine) or np.any(positions < 0):
            raise ValueError("Invalid image candidate rows")
        predictions = self.predict(vector.reshape(1, -1))[0]
        scores = cosine.astype("float32", copy=True)
        for field, weight in zip(FIELDS, weights):
            scores += weight * predictions[self.product_codes[field][positions]]
        order = np.argsort(-scores, kind="stable")
        # Monotonic display scaling preserves score order within [-1, 1].
        display = np.tanh(scores[order])
        return positions[order], display

    @classmethod
    def load(cls, path: Path, products: list[dict], index_path: Path,
             metadata_path: Path) -> "ImageAttributeRanker":
        manifest = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if (not manifest.get("validated") or manifest["model_sha256"] != file_hash(path)
                or manifest["index_sha256"] != file_hash(index_path)
                or manifest["metadata_sha256"] != file_hash(metadata_path)):
            raise ValueError("Image attribute model provenance does not match the index")
        with np.load(path, allow_pickle=False) as data:
            return cls(data["coefficients"], data["bias"], manifest["classes"], products,
                       tuple(manifest["weights"]), manifest["candidate_count"])
