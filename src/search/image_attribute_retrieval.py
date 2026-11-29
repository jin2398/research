"""Retrieve additional image candidates from likely catalog attribute groups."""

from __future__ import annotations

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np

from .image_attributes import FIELDS
from .review_dataset import file_hash

GROUP_LIMIT = 16
ROWS_PER_GROUP = 160


class QueryPool(NamedTuple):
    rows: np.ndarray
    cosine: np.ndarray
    log_match: np.ndarray
    confidence: float
    baseline: np.ndarray
    baseline_scores: np.ndarray
    predicted_attributes: tuple[str, ...]
    expanded_rows: int


def probability(logits):
    scaled = np.exp(logits - np.max(logits))
    return scaled / scaled.sum()


class AttributeCatalog:
    def __init__(self, classes, params, products, color_prior, baseline):
        self.classes = classes
        self.params = params
        self.color_prior = color_prior
        self.baseline = baseline
        columns = []
        for field in FIELDS:
            lookup = {value: i for i, value in enumerate(classes[field])}
            columns.append([lookup[p[field]] for p in products])
        self.codes = np.column_stack(columns).astype("int32")
        self.group_codes, inverse = np.unique(self.codes, axis=0, return_inverse=True)
        count = np.bincount(inverse)
        sorted_rows = np.argsort(inverse, kind="stable")
        blocks = np.split(sorted_rows, np.cumsum(count)[:-1])
        random = np.random.default_rng(42)
        self.group_rows = [np.sort(random.choice(block, ROWS_PER_GROUP, replace=False))
                           if len(block) > ROWS_PER_GROUP else block for block in blocks]
        self.color_indexes = self.codes[:, 1]
        self.color_representatives = np.full(len(classes["color"]), -1, dtype="int64")
        self.color_representatives[self.color_indexes] = np.arange(len(products))
        if np.any(self.color_representatives < 0):
            raise ValueError("Every predicted color should have a catalog example")

    @classmethod
    def load(cls, model: Path, directory: Path, products, color_prior, baseline):
        record = json.loads(model.with_suffix(".json").read_text(encoding="utf-8"))
        expected = {model: "model_sha256", directory / "products.index": "index_sha256",
                    directory / "products.jsonl": "metadata_sha256"}
        if any(file_hash(path) != record[key] for path, key in expected.items()):
            raise ValueError("Attribute classifier does not match the verified catalog")
        with np.load(model, allow_pickle=False) as saved:
            params = {name: saved[name] for name in saved.files}
        return cls(record["classes"], params, products, color_prior, baseline)

    def posteriors(self, vector, descriptor, rows, cosine):
        model = self.params
        x = (vector[0] - model["center"]) / model["scale"]
        hidden = np.maximum(x @ model["hidden_weight"] + model["hidden_bias"], 0.)
        probabilities = [probability(hidden @ model[f"weight_{i}"] + model[f"bias_{i}"])
                         for i, _ in enumerate(FIELDS)]
        if len(rows):
            neighbors, distances = rows[:16], cosine[:16]
            weights = probability((distances - distances[0]) / .035)
            for i, p in enumerate(probabilities):
                consensus = np.bincount(self.codes[neighbors, i], weights=weights, minlength=len(p))
                probabilities[i] = .88 * p + .12 * consensus
        pixel = self.color_prior.candidate_scores(descriptor, self.color_representatives)
        if pixel.sum() > 0:
            probabilities[1] = .85 * probabilities[1] + .15 * pixel / pixel.sum()
        return probabilities

    def prepare(self, index, vector, descriptor, top_k=10, excluded=frozenset()):
        old_scores, old_rows = self.baseline.search(index, vector, descriptor, top_k, excluded)
        distances, indices = index.search(vector, min(index.ntotal, 128 + len(excluded)))
        keep = indices[0] >= 0
        if excluded:
            keep &= np.fromiter((row not in excluded for row in indices[0]), bool, len(keep))
        rows = indices[0][keep][:128]
        cosine = distances[0][keep][:128]
        probabilities = self.posteriors(vector, descriptor, rows, cosine)
        confidence = float(np.prod([p.max() for p in probabilities]))
        predicted = tuple(self.classes[field][int(p.argmax())] for field, p in zip(FIELDS, probabilities))
        logs = [np.log(np.maximum(p, 1e-5)) for p in probabilities]
        group_score = sum(p[self.group_codes[:, i]] for i, p in enumerate(logs))
        chosen = np.argsort(-group_score, kind="stable")[:GROUP_LIMIT]
        extra = np.concatenate([self.group_rows[i] for i in chosen])
        blocked = np.r_[rows, np.fromiter(excluded, dtype="int64") if excluded else []]
        extra = extra[~np.isin(extra, blocked)]
        addition = index.reconstruct_batch(np.ascontiguousarray(extra, dtype="int64")) @ vector[0]
        rows = np.r_[rows, extra]
        cosine = np.r_[cosine, addition]
        match = sum(p[self.codes[rows, i]] for i, p in enumerate(logs))
        match = np.clip(match - group_score[chosen[0]], -12, 0)
        return QueryPool(rows, cosine, match, confidence, old_rows[0], old_scores[0], predicted, len(extra))


class ExpandedImageRanking:
    method_name = "clip_image_expanded_attributes"

    def __init__(self, catalog, *, blend, protection, min_confidence, margin):
        if (not 0 <= blend <= .3 or not 0 <= protection < 10
                or not 0 <= min_confidence <= 1 or not 0 <= margin <= .3):
            raise ValueError("Invalid expanded image ranking policy")
        self.catalog = catalog
        self.blend = blend
        self.protection = protection
        self.min_confidence = min_confidence
        self.margin = margin

    def select(self, pool, top_k=10):
        if pool.confidence < self.min_confidence or not len(pool.rows):
            return pool.baseline_scores[:top_k], pool.baseline[:top_k]
        # New candidates must beat the best current items after paying a
        # margin. The model never requires an inferred attribute to match.
        scores = pool.cosine + self.blend * pool.log_match
        scores -= self.margin * ~np.isin(pool.rows, pool.baseline[:10])
        ordered = np.argsort(-scores, kind="stable")
        prefix = pool.baseline[:self.protection]
        eligible = pool.rows[ordered]
        retained = np.r_[prefix, eligible[~np.isin(eligible, prefix)][:10-len(prefix)]]
        remainder = pool.baseline[~np.isin(pool.baseline, retained)]
        ranked = np.r_[retained, remainder][:top_k]
        if len(ranked) < top_k:
            ranked = np.r_[ranked, eligible[~np.isin(eligible, ranked)]][:top_k]
        # This is a display affinity. Its numeric scale remains within the API schema.
        lookup = dict(zip(pool.rows, scores))
        lookup.update({key: val for key, val in zip(pool.baseline, pool.baseline_scores) if key not in lookup})
        display = np.minimum.accumulate(np.clip([lookup[row] for row in ranked], -1., 1.))
        return display, ranked

    def search(self, index, vector, descriptor, top_k, excluded=frozenset()):
        pool = self.catalog.prepare(index, vector, descriptor, max(10, top_k+10), excluded)
        scores, rows = self.select(pool, top_k)
        return scores[None, :], rows[None, :]
