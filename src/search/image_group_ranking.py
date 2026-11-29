"""Rank joint attribute groups, then put several plausible groups in the result list."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .image_attribute_retrieval import ExpandedImageRanking


class GroupPool(NamedTuple):
    rows: np.ndarray
    cosine: np.ndarray
    groups: np.ndarray
    features: np.ndarray
    prior: np.ndarray
    baseline: np.ndarray
    baseline_scores: np.ndarray


class GroupEvidence:
    def __init__(self, catalog, baseline_policy):
        self.catalog = catalog
        self.reference = ExpandedImageRanking(catalog, **baseline_policy)
        _, self.group_for_row = np.unique(catalog.codes, axis=0, return_inverse=True)

    def prepare(self, index, vector, descriptor, top_k=10, excluded=frozenset()):
        pool = self.catalog.prepare(index, vector, descriptor, max(10, top_k+10), excluded)
        baseline_scores, baseline = self.reference.select(pool, max(10, top_k+10))
        return self.extract(pool, vector, descriptor, baseline, baseline_scores)

    def extract(self, pool, vector, descriptor, baseline, baseline_scores):
        exact_groups, inverse = np.unique(self.group_for_row[pool.rows], return_inverse=True)
        counts = np.bincount(inverse)
        best = np.full(len(exact_groups), -1., dtype="float32")
        np.maximum.at(best, inverse, pool.cosine)
        near = np.zeros(len(exact_groups), dtype="float32")
        # Include only visual neighbors in the neighborhood signal.
        visual_count = len(pool.rows) - pool.expanded_rows
        nearest = min(16, visual_count)
        np.add.at(near, inverse[:nearest], np.arange(16, 16-nearest, -1, dtype="float32"))
        probabilities = self.catalog.posteriors(vector, descriptor,
            pool.rows[:visual_count], pool.cosine[:visual_count])
        codes = self.catalog.group_codes[exact_groups]
        classes = np.column_stack([p[codes[:, i]] for i, p in enumerate(probabilities)])
        logs = np.log(np.maximum(classes, 1e-5))
        pixel = self.catalog.color_prior.candidate_scores(descriptor, self.catalog.color_representatives)
        features = np.column_stack((classes, logs, best, np.log1p(counts),
            near / 136, pixel[codes[:, 1]], classes[:, 0] * classes[:, 2],
            classes[:, 1] * pixel[codes[:, 1]], np.prod(classes, axis=1))).astype("float32")
        by_group = GroupPool(pool.rows, pool.cosine, inverse, features, pool.log_match,
                             baseline, baseline_scores)
        return by_group, exact_groups


class JointImageRanking:
    method_name = "clip_image_joint_attributes"

    def __init__(self, evidence, scales, coefficients, *, blend, margin, diversity, protection):
        if (not 0 <= blend <= .25 or not 0 <= margin <= .2 or not 0 <= diversity <= .15
                or not 0 <= protection <= 9 or np.any(scales <= 0)):
            raise ValueError("Invalid joint ranking parameters")
        self.evidence = evidence
        self.scales = scales
        self.coefficients = coefficients
        self.blend, self.margin, self.diversity = blend, margin, diversity
        self.protection = protection

    def group_scores(self, pool):
        raw = (pool.features / self.scales) @ self.coefficients
        return np.clip(raw - raw.max(), -5, 0)[pool.groups]

    def order(self, pool, group_scores, base_members, baseline_indexes=None):
        scores = pool.cosine + self.blend * group_scores
        scores -= self.margin * ~base_members
        if baseline_indexes is None:
            idx = {row: i for i, row in enumerate(pool.rows)}
            baseline_indexes = [idx.get(row, -1) for row in pool.baseline[:10]]
        selected = [i for i in baseline_indexes[:self.protection] if i >= 0]
        weight = scores.copy()
        for item in selected:
            weight[pool.groups == pool.groups[item]] -= self.diversity
            weight[item] = -np.inf
        while len(selected) < min(10, len(pool.rows)):
            item = int(weight.argmax())
            selected.append(item)
            weight[pool.groups == pool.groups[item]] -= self.diversity
            weight[item] = -np.inf
        return pool.rows[selected], scores[selected]

    def search(self, index, vector, descriptor, top_k, excluded=frozenset()):
        pool, _ = self.evidence.prepare(index, vector, descriptor, top_k, excluded)
        if not len(pool.rows):
            return pool.baseline_scores[None, :top_k], pool.baseline[None, :top_k]
        chosen, scores = self.order(pool, self.group_scores(pool), np.isin(pool.rows, pool.baseline[:10]))
        tail = ~np.isin(pool.baseline, chosen)
        ordered = np.r_[chosen, pool.baseline[tail]][:top_k]
        display = np.minimum.accumulate(np.clip(np.r_[scores, pool.baseline_scores[tail]][:top_k], -1, 1))
        return display[None, :], ordered[None, :]
