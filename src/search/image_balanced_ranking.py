"""Keep a limited set of strong visual candidates when adding learned evidence."""

from __future__ import annotations

import numpy as np

from .image_pair_ranking import ImagePairRanking


def reserve_candidates(baseline_scores, new_scores, top_k, reserved):
    """Include the strongest baseline rows, then order the result by new scores."""
    baseline = np.argsort(-baseline_scores, kind="stable")[:min(reserved, top_k)]
    learned = np.argsort(-new_scores, kind="stable")
    membership = np.zeros(len(learned), dtype=bool)
    membership[baseline] = True
    other = learned[~membership[learned]][:max(0, top_k - len(baseline))]
    membership[other] = True
    return learned[membership[learned]]


class ImageBalancedRanking(ImagePairRanking):
    method_name = "clip_image_attribute_rerank"

    def __init__(self, evidence, means, deviations, coefficients, *, blend, reserved):
        if not np.isfinite(blend) or not 0 < blend <= .06 or not 1 <= reserved <= 10:
            raise ValueError("Invalid baseline-candidate protection settings")
        super().__init__(evidence, means, deviations, coefficients, 128, 0, blend, False)
        self.reserved = reserved

    def search(self, index, vector, descriptor, top_k, excluded=frozenset()):
        rows, cosine = self.pool(index, vector, top_k, excluded)
        if not len(rows):
            return cosine[None, :], rows[None, :]
        base = cosine + .05 * self.evidence.color_prior.candidate_scores(descriptor, rows)
        features = self.evidence.features(vector, descriptor, rows, cosine)
        scores = base + self.blend * self.adjustment(features)
        order = reserve_candidates(base, scores, top_k, self.reserved)
        return (scores[order] / (1.05 + self.blend))[None, :], rows[order][None, :]
