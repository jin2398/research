"""Lightweight image-only reranking using a verified photo-color prior."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .image_color_prior import ImageColorPrior
from .review_dataset import file_hash

MANIFEST = "image_color_ranking.json"
logger = logging.getLogger(__name__)


class ImageColorRanking:
    def __init__(self, prior: ImageColorPrior, depth: int, weight: float):
        if not 10 <= depth <= 1000 or not np.isfinite(weight) or not 0 < weight <= 1:
            raise ValueError("Invalid color re-ranking settings")
        self.prior = prior
        self.depth = depth
        self.weight = weight

    @classmethod
    def from_verified_artifact(cls, artifacts_dir: Path, products: list[dict]) -> ImageColorRanking | None:
        marker = artifacts_dir / MANIFEST
        if not marker.is_file():
            return None
        model = artifacts_dir.parent / "image_color_prior_v4.npz"
        try:
            record = json.loads(marker.read_text(encoding="utf-8"))
            if (record["validated"] is not True
                    or record["index_sha256"] != file_hash(artifacts_dir / "products.index")
                    or record["model_sha256"] != file_hash(model)
                    or record["model_manifest_sha256"] != file_hash(model.with_suffix(".json"))):
                raise ValueError("Artifact hashes do not match the verified index and color prior")
            prior = ImageColorPrior.load(model, products, artifacts_dir / "products.jsonl")
            return cls(prior, record["candidate_depth"], record["color_weight"])
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.warning("Image color reranking inactive: %s", exc)
            return None

    def search(self, index, vector: NDArray, descriptor: NDArray, top_k: int,
               excluded: frozenset[int] = frozenset()) -> tuple[NDArray, NDArray]:
        depth = max(top_k, self.depth)
        distances, offsets = index.search(vector, min(index.ntotal, depth + len(excluded)))
        positions = offsets[0]
        keep = positions >= 0
        if excluded:
            keep &= np.fromiter((row not in excluded for row in positions), dtype=bool, count=len(positions))
        rows = positions[keep][:depth]
        adjusted = distances[0][keep][:depth] + self.weight * self.prior.candidate_scores(descriptor, rows)
        order = np.argsort(-adjusted, kind="stable")[:top_k]
        return (adjusted[order] / (1 + self.weight))[None, :], rows[order][None, :]
