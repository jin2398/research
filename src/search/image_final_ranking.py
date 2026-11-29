"""Serve the verified top-ten reorder while preserving v4's candidate set."""

from __future__ import annotations

import json
import logging

import numpy as np

from .image_balanced_ranking import ImageBalancedRanking, reserve_candidates
from .image_pair_ranking import CandidateEvidence
from .review_dataset import file_hash

MANIFEST = "image_pair_ranking.json"
logger = logging.getLogger(__name__)


class ImageTopTenRanking(ImageBalancedRanking):
    def search(self, index, vector, descriptor, top_k, excluded=frozenset()):
        rows, cosine = self.pool(index, vector, max(10, top_k), excluded)
        if not len(rows):
            return cosine[None, :], rows[None, :]
        base = cosine + .05 * self.evidence.color_prior.candidate_scores(descriptor, rows)
        features = self.evidence.features(vector, descriptor, rows, cosine)
        learned = base + self.blend * self.adjustment(features)
        leading = reserve_candidates(base, learned, 10, 10)
        trailing = np.argsort(-base, kind="stable")[10:top_k]
        ranking = np.r_[leading, trailing][:top_k]
        scores = np.r_[learned[leading], base[trailing]][:top_k] / (1.05 + self.blend)
        # The first ten have their own ranking rule. Keep the displayed score
        # non-increasing across the boundary, including on the shopping page.
        return np.minimum.accumulate(scores)[None, :], rows[ranking][None, :]


def load_final_image_ranking(artifacts_dir, products, color_prior):
    marker = artifacts_dir / MANIFEST
    if not marker.is_file():
        return None
    model = artifacts_dir.parent / "image_pair_ranking_v5.npz"
    color_model = artifacts_dir.parent / "image_color_prior_v4.npz"
    try:
        record = json.loads(marker.read_text(encoding="utf-8"))
        paths = {"index_sha256": artifacts_dir / "products.index", "model_sha256": model,
                 "model_manifest_sha256": model.with_suffix(".json"), "color_model_sha256": color_model,
                 "color_model_manifest_sha256": color_model.with_suffix(".json")}
        if record["validated"] is not True or any(record[key] != file_hash(path) for key, path in paths.items()):
            raise ValueError("Final image ranking artifacts do not match their validation")
        settings = record["settings"]
        if settings["reserved"] != 10:
            raise ValueError("The final serving method must preserve the existing top ten")
        model_manifest = json.loads(model.with_suffix(".json").read_text(encoding="utf-8"))
        if model_manifest["metadata_sha256"] != file_hash(artifacts_dir / "products.jsonl"):
            raise ValueError("Candidate model metadata does not match the index")
        with np.load(model, allow_pickle=False) as saved:
            evidence = CandidateEvidence(products, saved["head_weight"], saved["head_bias"],
                                         model_manifest["classes"], color_prior)
            return ImageTopTenRanking(evidence, saved["means"], saved["deviations"],
                                      saved["coefficients"], **settings)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logger.warning("Final image re-ranking inactive: %s", exc)
        return None
