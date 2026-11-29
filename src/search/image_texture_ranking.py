"""Use pattern evidence from the query photo to re-rank the same v9 candidates."""

from __future__ import annotations

import json

import numpy as np

from .image_attribute_retrieval import probability
from .image_color_prior import describe_color
from .image_shortlist_ranking import ShortlistRanking
from .image_texture_features import describe_texture
from .review_dataset import file_hash


def _predict(params, prefix, values):
    split = lambda key: params[f"{prefix}_{key}"]
    standardized = (values - split("mean")) / split("scale")
    features = np.maximum(standardized @ split("input_weight") + split("input_bias"), 0)
    return probability(features @ split("output_weight") + split("output_bias"))


class PatternEvidence:
    def __init__(self, params, patterns, products):
        self.params = params
        self.patterns = patterns
        lookup = {name: i for i, name in enumerate(patterns)}
        self.codes = np.array([lookup[p["pattern"]] for p in products], dtype="int64")
        pairs = {}
        self.color_categories = np.array([
            pairs.setdefault((p["category_small"], p["color"]), len(pairs)) for p in products
        ], dtype="int64")
        if not all(np.all(np.isfinite(v)) for v in params.values()) or any(
                np.any(params[f"{prefix}_scale"] <= 0) for prefix in ("clip", "full")):
            raise ValueError("Invalid texture model coefficients")

    @classmethod
    def load(cls, path, directory, products):
        data = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        checks = {path: "model_sha256", directory / "products.index": "index_sha256",
                  directory / "products.jsonl": "metadata_sha256"}
        if any(file_hash(file) != data[key] for file, key in checks.items()):
            raise ValueError("Texture model provenance does not match the index")
        with np.load(path, allow_pickle=False) as saved:
            params = {key: saved[key] for key in saved.files}
        return cls(params, data["patterns"], products)

    def predict(self, vector, texture):
        return (_predict(self.params, "clip", vector),
                _predict(self.params, "full", np.concatenate((vector, texture))))


class TextureRanking:
    method_name = "clip_image_texture_rerank"

    def __init__(self, reference, evidence, *, strength, confidence, reserve, mode):
        if not 0 <= strength <= 1.5 or not 0 <= confidence <= 1 or not 0 <= reserve <= 9:
            raise ValueError("Invalid texture re-ranking policy")
        if mode not in ("residual", "posterior", "coverage_swap", "novel_pattern_swap"):
            raise ValueError("Unknown texture correction mode")
        self.reference, self.evidence = reference, evidence
        self.strength, self.confidence, self.mode, self.reserve = strength, confidence, mode, reserve
        self.ranker = ShortlistRanking(reference.reference, reference.model,
            weight=reference.weight, coverage=reference.coverage, reserve=reserve,
            concentration=reference.concentration, extra_groups=reference.extra_groups)

    @staticmethod
    def describe_image(image):
        return describe_color(image), describe_texture(image)

    def rank(self, slate, clip, full, baseline, baseline_scores, top_k=10):
        if not len(slate.rows) or full.max() < self.confidence or self.strength == 0:
            return baseline_scores[:top_k], baseline[:top_k]
        if self.mode in ("coverage_swap", "novel_pattern_swap"):
            return self.swap_duplicates(slate, clip, full, baseline, baseline_scores, top_k)
        pattern_by_group = np.full(len(slate.expected), -1, dtype="int64")
        pattern_by_group[slate.groups] = self.evidence.codes[slate.rows]
        touched = pattern_by_group >= 0
        labels = pattern_by_group[touched]
        p = np.log(np.maximum(full[labels], .005))
        if self.mode == "residual":
            p -= np.log(np.maximum(clip[labels], .005))
        else:
            p -= float(np.log(max(full.max(), .005)))
        weights = slate.expected.copy()
        weights[touched] *= np.exp(self.strength * p.clip(-1.8, 1.8))
        weights /= max(weights.sum(), 1e-8)
        updated = slate._replace(expected=weights, baseline=baseline, baseline_scores=baseline_scores)
        return self.ranker.rank(updated, top_k)

    def swap_duplicates(self, slate, clip, full, baseline, baseline_scores, top_k):
        """Replace later duplicates only, preserving every first attribute match."""
        head = baseline[:10].copy()
        head_scores = baseline_scores[:len(head)].copy()
        pairs, patterns = self.evidence.color_categories, self.evidence.codes
        candidates = slate.rows
        original = {row: i for i, row in enumerate(candidates)}
        candidate_patterns = patterns[candidates]
        texture_lift = full - clip
        group_counts = {}
        for row in head:
            group = (pairs[row], patterns[row])
            group_counts[group] = group_counts.get(group, 0) + 1
        novel = self.mode == "novel_pattern_swap"
        occupied = np.isin(candidates, head)
        first = set()
        for slot, row in enumerate(baseline[:10]):
            group = (pairs[row], patterns[row])
            if group not in first:
                first.add(group)
                continue
            if slot < self.reserve or row not in original:
                continue
            pattern = patterns[row]
            eligible = ((pairs[candidates] == pairs[row]) & ~occupied & (candidate_patterns != pattern)
                        & (full[candidate_patterns] >= self.confidence))
            improvement = slate.cosine - slate.cosine[original[row]]
            if novel:
                # Spend a duplicated slot on one strongly supported but
                # unrepresented pattern in the same color/category.
                seen_patterns = [other for pair, other in group_counts if pair == pairs[row]]
                eligible &= ~np.isin(candidate_patterns, seen_patterns) & (texture_lift[candidate_patterns] > 0)
                improvement += self.strength * (full[candidate_patterns] - full[pattern] / group_counts[group])
            else:
                eligible &= ((full[candidate_patterns] > full[pattern])
                             & (texture_lift[candidate_patterns] > texture_lift[pattern]))
                improvement += self.strength * (texture_lift[candidate_patterns] - texture_lift[pattern])
            improvement[~eligible] = -np.inf
            best = int(improvement.argmax())
            if improvement[best] > 0:
                head[slot] = candidates[best]
                occupied[best] = True
                new_group = (pairs[candidates[best]], candidate_patterns[best])
                group_counts[new_group] = group_counts.get(new_group, 0) + 1
                group_counts[group] -= 1
                affinity = slate.expected[slate.groups[best]]
                head_scores[slot] = (slate.cosine[best] + self.reference.weight * np.sqrt(affinity)) / (
                    1 + self.reference.weight)
        tail = ~np.isin(baseline, head)
        ordered = np.r_[head, baseline[tail]][:top_k]
        display = np.r_[head_scores, baseline_scores[tail]][:top_k]
        return np.minimum.accumulate(display), ordered

    def search(self, index, vector, descriptor, top_k, excluded=frozenset()):
        color, texture = descriptor
        slate = self.reference.prepare(index, vector, color, top_k, excluded)
        scores, rows = self.reference.rank(slate, max(10, top_k+10))
        clip, full = self.evidence.predict(vector[0], texture)
        result, ranked = self.rank(slate, clip, full, rows, scores, top_k)
        return result[None, :], ranked[None, :]
