"""Re-rank a shortlist using a learned probability over complete attribute groups."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from .image_attribute_retrieval import probability


class Slate(NamedTuple):
    rows: np.ndarray
    cosine: np.ndarray
    groups: np.ndarray
    expected: np.ndarray
    baseline: np.ndarray
    baseline_scores: np.ndarray


def group_inputs(pool):
    """Summarize visual support beyond the best item of each exact group."""
    count = len(pool.features)
    global_best = pool.cosine.max()
    relative = pool.cosine - global_best
    weights = np.exp(relative / .045)
    mass = np.bincount(pool.groups, weights=weights, minlength=count)
    average = np.bincount(pool.groups, weights=weights * relative, minlength=count) / np.maximum(mass, 1e-8)
    # Near the best visual match, mass captures several independent clues;
    # track the strongest similarity as well so large groups do not win on size.
    local_rank = np.argsort(-pool.cosine, kind="stable")[:10]
    close = np.bincount(pool.groups[local_rank], minlength=count)
    fields = pool.features
    return np.column_stack((fields, fields[:, 6] - global_best, np.log1p(mass),
                            average, close / 10, np.log1p(mass) * fields[:, 12])).astype("float32")


class GroupProbability:
    def __init__(self, params):
        keys = ("mean", "scale", "input_weight", "input_bias", "output_weight", "output_bias")
        self.params = {key: params[key] for key in keys}
        if not all(np.all(np.isfinite(value)) for value in self.params.values()) or np.any(params["scale"] <= 0):
            raise ValueError("Invalid shortlist model coefficients")

    def posterior(self, features):
        p = self.params
        scaled = (features - p["mean"]) / p["scale"]
        hidden = np.maximum(scaled @ p["input_weight"] + p["input_bias"], 0)
        logits = (hidden @ p["output_weight"] + p["output_bias"]).reshape(-1)
        return probability(logits)


class ShortlistRanking:
    method_name = "clip_image_shortlist_rerank"
    depth = 100

    def __init__(self, reference, model, *, weight, coverage, reserve, concentration, extra_groups):
        if (not 0 <= weight <= .4 or not 0 <= coverage <= .2 or not 0 <= reserve <= 9
                or not 0 <= concentration <= .2 or not 0 <= extra_groups <= 8):
            raise ValueError("Invalid shortlist ranking settings")
        self.reference, self.model = reference, model
        self.weight, self.coverage, self.reserve = weight, coverage, reserve
        self.concentration, self.extra_groups = concentration, extra_groups

    def prepare(self, index, vector, descriptor, top_k=10, excluded=frozenset()):
        pool, _ = self.reference.evidence.prepare(index, vector, descriptor, top_k, excluded)
        if not len(pool.rows):
            return Slate(pool.rows, pool.cosine, pool.groups, np.empty(0), pool.baseline, pool.baseline_scores)
        group_scores = self.reference.group_scores(pool)
        membership = np.isin(pool.rows, pool.baseline[:10])
        reference_items, reference_scores = self.reference.order(pool, group_scores, membership)
        tail = ~np.isin(pool.baseline, reference_items)
        reference_list = np.r_[reference_items, pool.baseline[tail]]
        reference_values = np.r_[reference_scores, pool.baseline_scores[tail]]

        posterior = self.model.posterior(group_inputs(pool))
        reference_logits = ((pool.features / self.reference.scales) @ self.reference.coefficients)
        # The listwise fit can be more confident than the original pairwise
        # model. Blend evidence before allocating several slots to one group.
        expected = .75 * posterior + .25 * probability(reference_logits / 1.5)
        similarities = pool.cosine + self.reference.blend * group_scores - self.reference.margin * ~membership
        order = np.argsort(-similarities, kind="stable")
        shortlist = np.zeros(len(order), dtype=bool)
        shortlist[order[:self.depth]] = True
        shortlist |= np.isin(pool.rows, reference_items)
        if self.extra_groups:
            for g in np.argsort(-expected, kind="stable")[:self.extra_groups]:
                shortlist[order[pool.groups[order] == g][:6]] = True
        return Slate(pool.rows[shortlist], pool.cosine[shortlist], pool.groups[shortlist],
                     expected, reference_list, reference_values)

    def rank(self, slate, top_k=10):
        if not len(slate.rows):
            return slate.baseline_scores[:top_k], slate.baseline[:top_k]
        affinity = slate.expected[slate.groups]
        preferred = slate.cosine + self.weight * np.sqrt(affinity)
        utility = preferred + self.coverage * np.sqrt(affinity)
        count = np.zeros(len(slate.expected), dtype="int32")
        row_positions = {row: i for i, row in enumerate(slate.rows)}
        selected = [row_positions[row] for row in slate.baseline[:self.reserve] if row in row_positions]
        for slot in selected:
            group = slate.groups[slot]
            count[group] += 1
            matched = slate.groups == group
            utility[matched] = preferred[matched] - self.concentration * np.log1p(count[group])
        utility[selected] = -np.inf
        while len(selected) < min(10, len(slate.rows)):
            slot = int(utility.argmax())
            selected.append(slot)
            group = slate.groups[slot]
            count[group] += 1
            matched = (slate.groups == group) & np.isfinite(utility)
            utility[matched] = preferred[matched] - self.concentration * np.log1p(count[group])
            utility[slot] = -np.inf
        head = slate.rows[selected]
        tail = ~np.isin(slate.baseline, head)
        order = np.r_[head, slate.baseline[tail]][:top_k]
        display = np.minimum.accumulate(np.clip(
            np.r_[preferred[selected] / (1 + self.weight), slate.baseline_scores[tail]][:top_k], -1, 1))
        return display, order

    def search(self, index, vector, descriptor, top_k, excluded=frozenset()):
        scores, rows = self.rank(self.prepare(index, vector, descriptor, top_k, excluded), top_k)
        return scores[None, :], rows[None, :]
