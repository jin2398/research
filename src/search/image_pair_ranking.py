"""Learn how image similarity and attribute evidence trade off among candidates."""

from __future__ import annotations

import numpy as np

from .image_attributes import FIELDS, ImageAttributeRanker
from .image_neighbor_evidence import ImageNeighborEvidence


class CandidateEvidence:
    def __init__(self, products, coefficients, bias, classes, color_prior):
        self.attributes = ImageAttributeRanker(coefficients, bias, classes, products, (0, 0, 0))
        self.neighbors = ImageNeighborEvidence(products)
        self.color_prior = color_prior

    def features(self, vector, descriptor, rows, cosine):
        head = self.attributes
        predicted = head.predict(vector)[0]
        attributes = np.column_stack([predicted[head.product_codes[field][rows]] for field in FIELDS])
        attributes = attributes.clip(0, 1)
        local = self.neighbors.components(rows, cosine)
        photo = self.color_prior.candidate_scores(descriptor, rows)
        category, color, pattern = attributes.T
        gap = cosine[0] - cosine
        return np.column_stack((cosine, gap, attributes, local, photo, category * pattern,
                                color * photo, category * color * pattern)).astype("float32", copy=False)


class ImagePairRanking:
    def __init__(self, evidence, means, deviations, coefficients, depth, search_width, blend, keep_first):
        self.evidence = evidence
        self.means = means
        self.deviations = deviations
        self.coefficients = coefficients
        self.depth = depth
        self.search_width = search_width
        self.blend = blend
        self.keep_first = keep_first

    def pool(self, index, vector, top_k, excluded=frozenset()):
        depth = max(self.depth, top_k)
        count = min(index.ntotal, depth + len(excluded))
        if self.search_width:
            import faiss

            parameters = faiss.SearchParametersHNSW()
            parameters.efSearch = max(self.search_width, depth)
            distances, offsets = index.search(vector, count, params=parameters)
        else:
            distances, offsets = index.search(vector, count)
        positions = offsets[0]
        alive = positions >= 0
        if excluded:
            alive &= np.fromiter((row not in excluded for row in positions), bool, len(positions))
        return positions[alive][:depth], distances[0][alive][:depth]

    def adjustment(self, features):
        # Tanh bounds the change a learned score can cause on any new photo.
        return np.tanh(((features - self.means) / self.deviations) @ self.coefficients / 3)

    def ordering(self, vector, descriptor, rows, cosine, top_k, first=None):
        scores = cosine + .05 * self.evidence.color_prior.candidate_scores(descriptor, rows)
        if self.blend:
            features = self.evidence.features(vector, descriptor, rows, cosine)
            scores += self.blend * self.adjustment(features)
        order = np.argsort(-scores, kind="stable")
        if first is not None:
            index = np.flatnonzero(rows == first)
            if len(index):
                order = np.r_[index, order[order != index[0]]]
        top = order[:top_k]
        display = scores[top] / (1.05 + self.blend)
        if first is not None and len(display) > 1:
            display[0] = max(display[0], display[1])
        return display, rows[top]

    def search(self, index, vector, descriptor, top_k, excluded=frozenset()):
        rows, cosine = self.pool(index, vector, top_k, excluded)
        if not len(rows):
            return cosine[None, :], rows[None, :]
        first = None
        if self.keep_first:
            # Use the v4 candidate route to protect its top result.
            from .image_color_ranking import ImageColorRanking

            baseline = ImageColorRanking(self.evidence.color_prior, 128, .05)
            _, leader = baseline.search(index, vector, descriptor, 1, excluded)
            first = leader[0, 0] if leader.size else None
        scores, ranked = self.ordering(vector, descriptor, rows, cosine, top_k, first)
        return scores[None, :], ranked[None, :]
