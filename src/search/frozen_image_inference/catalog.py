"""Load the catalog ranker and build image candidate groups."""

from __future__ import annotations

from dataclasses import dataclass
from src.search.auto_evaluation import CatalogLabels
from src.search.clip_faiss import SearchConfig
from src.search.image_attribute_retrieval import probability
from src.search.image_color_ranking import ImageColorRanking
from src.search.image_expanded_serving import load_expanded_ranker, load_joint_ranker, load_shortlist_ranker
from src.search.image_final_ranking import load_final_image_ranking
from src.search.image_shortlist_ranking import group_inputs
from torch import nn
import csv
import faiss
import json
import numpy as np
import torch

from . import constants as _stage_constants


def _load_baseline(config):
    products, families = _sources(config)
    directory = config.artifacts_dir
    color = ImageColorRanking.from_verified_artifact(directory, products)
    if color is None:
        raise ValueError("Frozen image search requires the verified color model")
    pair = load_final_image_ranking(directory, products, color.prior)
    if pair is None:
        raise ValueError("Frozen image search requires the verified pair ranker")
    expanded = load_expanded_ranker(directory, products, color.prior, pair)
    if expanded is None:
        raise ValueError("Frozen image search requires the verified expanded ranker")
    joint = load_joint_ranker(directory, expanded)
    if joint is None:
        raise ValueError("Frozen image search requires the verified joint ranker")
    ranker = load_shortlist_ranker(directory, joint)
    if ranker is None:
        raise ValueError("Frozen image search requires the verified v9 ranker")
    return products, families, ranker


class _EvidenceCapture:
    def __init__(self, evidence):
        self.evidence = evidence
        self.pool = None
        self.groups = None

    def prepare(self, *args):
        self.pool, self.groups = self.evidence.prepare(*args)
        return self.pool, self.groups


class _CatalogHeads(nn.Module):
    def __init__(self, dimension, sizes):
        super().__init__()
        self.hidden = nn.Sequential(nn.Linear(dimension, 192), nn.LayerNorm(192), nn.GELU(), nn.Dropout(.15))
        self.heads = nn.ModuleList(nn.Linear(192, size) for size in sizes)

    def forward(self, vectors):
        features = self.hidden(vectors)
        return [head(features) for head in self.heads]


def _features(vectors):
    return torch.from_numpy(np.ascontiguousarray(vectors, dtype=np.float32)) * np.sqrt(vectors.shape[-1])


def _posteriors(model, counts, vector, group_codes):
    with torch.inference_mode():
        logits = [value[0].numpy() for value in model(_features(vector[None, :]))]
    # Fall back to compositional evidence for combinations with no exact-group
    # training example. It still gives them a score from the three marginals.
    marginals = []
    for field in range(3):
        known = counts[field].numpy() > 0
        score = np.where(known, logits[field], logits[field][known].min())
        marginals.append(score[group_codes[:, field]])
    marginal = probability((marginals[0] + marginals[1] + .85 * marginals[2]) / 1.4)
    exact = probability(np.where(counts[3].numpy() > 0, logits[3] / 1.2, -np.inf))
    return {"marginal": marginal, "joint": .55 * marginal + .45 * exact}


@dataclass
class _Slate:
    rows: np.ndarray
    groups: np.ndarray
    head: np.ndarray
    cosine: np.ndarray
    v9: np.ndarray
    catalog: np.ndarray
    group_features: np.ndarray
    group_sizes: np.ndarray
    relevant: set[str]


class _Experiment:


    def slate(self, key, vector, descriptor, blocked, relevant):
        builder = self.builder
        baseline = builder.make(key, vector, descriptor, blocked, relevant)
        pool, group_ids = builder.capture.pool, builder.capture.groups
        original = baseline.rows[baseline.head]
        positions = {row: i for i, row in enumerate(pool.rows)}
        head = np.array([positions[row] for row in original], dtype=np.int64)
        head_groups = pool.groups[head]

        group_count = len(group_ids)
        grouped = group_inputs(pool)
        ranker = builder.ranker
        joint = ranker.reference
        prior = (pool.features / joint.scales) @ joint.coefficients
        v9 = .75 * ranker.model.posterior(grouped) + .25 * probability(prior / 1.5)
        attributes = _posteriors(self.catalog, self.counts, vector, self.codes)
        scores = np.stack([attributes[name][group_ids] for name in ("marginal", "joint")], axis=1)
        scores /= scores.sum(axis=0, keepdims=True)
        catalog = scores[:, 1]
        sizes = builder.group_sizes[group_ids].copy()
        if blocked:
            sizes -= np.bincount(self.group_for_row[list(blocked)], minlength=len(self.codes))[group_ids]
        head_count = np.bincount(head_groups, minlength=group_count)
        first = np.zeros(group_count, dtype=np.float32)
        np.maximum.at(first, head_groups, _stage_constants._DISCOUNT[:len(head)])
        features = np.column_stack((grouped, np.log(v9.clip(1e-8)), np.log(scores.clip(1e-8)),
                                    head_count / 10, first, np.log1p(sizes), prior - prior.max()))
        return _Slate(pool.rows, pool.groups, head, pool.cosine, v9, catalog, features.astype(np.float32),
                     sizes, relevant), group_ids


def _group_utility_network(width):
    return nn.Sequential(nn.Linear(width, 64), nn.GELU(), nn.Dropout(.15), nn.Linear(64, 1))


def _evaluate_posteriors(slates, checkpoints):
    output = {}
    for name, rows in slates.items():
        scores = [{"v9": row.v9, "catalog": row.catalog} for row in rows]
        for arm, checkpoint in checkpoints.items():
            model = _group_utility_network(len(checkpoint["center"]))
            model.load_state_dict(checkpoint["weights"])
            model.eval()
            with torch.inference_mode():
                for score, row in zip(scores, rows, strict=True):
                    x = (torch.from_numpy(row.group_features) - checkpoint["center"]) / checkpoint["scale"]
                    score[arm] = probability(np.log(row.v9.clip(1e-8)) + model(x).numpy().reshape(-1))
        output[name] = list(zip(rows, scores, strict=True))
    return output


@dataclass
class _Query:
    id: str
    rows: np.ndarray
    groups: np.ndarray
    head: np.ndarray
    features: np.ndarray
    reference: np.ndarray
    relevant: set[str]
    hits: np.ndarray


class _CandidateLists:
    def __init__(self, config, bundle):
        products, families, self.ranker = bundle
        self.index = faiss.read_index(str(config.artifacts_dir / "products.index"))
        self.index.hnsw.efSearch = config.ef_search
        self.ids = np.array([row["product_id"] for row in products])
        self.catalog = CatalogLabels(products, families)
        self.positions = {pid: i for i, pid in enumerate(self.ids)}
        self.original = self.ranker.reference.evidence
        self.capture = _EvidenceCapture(self.original)
        self.group_sizes = np.bincount(self.original.group_for_row)

    def make(self, query_id, vector, color, blocked, relevant):
        self.ranker.reference.evidence = self.capture
        try:
            slate = self.ranker.prepare(self.index, vector[None, :], color, 10, blocked)
        finally:
            self.ranker.reference.evidence = self.original
        pool, groups = self.capture.pool, self.capture.groups
        head = self.ranker.rank(slate, 10)[1]
        row_map = {row: i for i, row in enumerate(slate.rows)}
        offsets = np.array([row_map[row] for row in head], dtype="int64")
        probability = slate.expected[slate.groups]
        prior = 16 * (slate.cosine + self.ranker.weight * np.sqrt(probability))
        group_features = group_inputs(pool)[slate.groups]
        feature_rows = np.column_stack((slate.cosine, slate.cosine - pool.cosine.max(), np.sqrt(probability),
                                       np.log(probability.clip(1e-8)), prior,
                                       np.log1p(self.group_sizes[groups[slate.groups]]), group_features))
        hits = np.isin(slate.rows, [self.positions[pid] for pid in relevant])
        return _Query(query_id, slate.rows, slate.groups, offsets, feature_rows.astype("float32"), prior, relevant, hits)


def _sources(config: SearchConfig) -> tuple[list[dict], dict[str, str]]:
    products = [json.loads(line) for line in (config.artifacts_dir / "products.jsonl").read_text(encoding="utf-8").splitlines()]
    with config.products_csv.open(encoding="utf-8-sig", newline="") as handle:
        families = {r["article_id"]: r["product_code"] for r in csv.DictReader(handle)}
    return products, families
