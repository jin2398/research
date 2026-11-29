"""Train a Delta-NDCG-weighted image ranker on the verified v9 shortlist."""

from __future__ import annotations

import argparse
import itertools
import json
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import faiss
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from scripts.evaluate_image_patch_matching import load_baseline
from scripts.experiment_image_candidate_rescue import EvidenceCapture, inputs
from scripts.experiment_image_group_allocation import FOLDER as PRIOR400
from scripts.experiment_image_ranking_v4 import frozen_inputs, hashes, query_vectors
from scripts.experiment_image_ranking_v5 import intervals
from scripts.experiment_image_ranking_v6 import metrics
from scripts.prepare_search_v3 import family_split
from scripts.prepare_search_v7 import FOLDER as V7
from scripts.prepare_search_v7 import PRIOR_PATHS, V6, freeze
from scripts.prepare_search_v8 import FOLDER as V8
from scripts.prepare_search_v9 import FOLDER as V9
from scripts.prepare_search_v10 import CONFIG_PATH, FOLDER as V10
from src.search.auto_evaluation import CatalogLabels
from src.search.clip_faiss import SearchConfig
from src.search.image_color_prior import describe_color
from src.search.image_shortlist_ranking import group_inputs
from src.search.review_dataset import file_hash

FOLDER = Path("data/search_eval/image_ndcg_ranker_20261127")
MODEL = FOLDER / "model.npz"
FIT_REPORT = FOLDER / "fit.json"
SELECTION = FOLDER / "selection.json"
REPORT = Path("docs/search_image_ndcg_ranker_20261127.json")
DISCOUNT = 1. / np.log2(np.arange(2, 12))
IDEAL = np.r_[0., DISCOUNT.cumsum()]


@dataclass
class Query:
    id: str
    rows: np.ndarray
    groups: np.ndarray
    head: np.ndarray
    features: np.ndarray
    reference: np.ndarray
    relevant: set[str]
    hits: np.ndarray


def prepare_holdout():
    previous = (V6 / "test/queries.jsonl", V7 / "valid/queries.jsonl", V7 / "test/queries.jsonl",
                *(folder / "test/queries.jsonl" for folder in (V8, V9, V10, PRIOR400)))
    freeze(FOLDER, {"test": 400}, (*PRIOR_PATHS, *previous), "ndcgrank-image-catalog-20261127",
           partition_map={"valid": "test", "test": "test"})


def fingerprint(config):
    artifact = config.artifacts_dir
    return hashes([Path(__file__), CONFIG_PATH, Path("src/search/image_shortlist_ranking.py"),
                   artifact / "image_shortlist_ranking.json", artifact / "products.index",
                   artifact / "products.jsonl", *(x / "freeze.json" for x in (V8, V9, V10, PRIOR400, FOLDER))])


class CandidateLists:
    def __init__(self, config, bundle):
        products, families, self.ranker = bundle
        self.index = faiss.read_index(str(config.artifacts_dir / "products.index"))
        self.index.hnsw.efSearch = config.ef_search
        self.ids = np.array([row["product_id"] for row in products])
        self.catalog = CatalogLabels(products, families)
        self.positions = {pid: i for i, pid in enumerate(self.ids)}
        self.original = self.ranker.reference.evidence
        self.capture = EvidenceCapture(self.original)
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
        return Query(query_id, slate.rows, slate.groups, offsets, feature_rows.astype("float32"), prior, relevant, hits)


def training_lists(config, builder, bundle):
    _, families, _ = bundle
    by_family = {}
    for row, pid in enumerate(builder.ids):
        family = families[pid]
        if family_split(family) == "train":
            by_family.setdefault(family, []).append(row)
    rng = random.Random(51227)
    families = sorted(by_family)
    rng.shuffle(families)
    cut = len(families) * 4 // 5
    selected = {"fit": rng.sample(families[:cut], 1800), "monitor": rng.sample(families[cut:], 500)}
    allowed = frozenset(pid for rows in by_family.values() for pid in builder.ids[rows])
    sources = [(part, family, rng.choice(by_family[family])) for part, values in selected.items() for family in values]
    grouped = {name: [] for name in selected}

    def descriptor(item):
        pid = builder.ids[item[2]]
        with Image.open(config.image_root / pid[:3] / f"{pid}.jpg") as raw, raw.convert("RGB") as photo:
            return describe_color(photo)

    with ThreadPoolExecutor(max_workers=4) as workers:
        for (part, family, row), color in zip(sources, workers.map(descriptor, sources), strict=True):
            pid = builder.ids[row]
            product = bundle[0][row]
            case = {"conditions": {"category": product["category_small"], "color": product["color"],
                                   "pattern": product["pattern"]}, "source_product_code": family,
                    "exclude_source_family": True}
            relevant = builder.catalog.relevant_ids(case) & allowed
            record = builder.make(pid, builder.index.reconstruct(row), color, frozenset(by_family[family]), relevant)
            # Evaluation-family catalog rows still participate in normal retrieval,
            # but no such item receives a training label or gradient.
            keep = np.array([builder.ids[i] in allowed for i in record.rows])
            if record.hits.any() and np.any(keep & ~record.hits):
                grouped[part].append((record.features[keep], record.reference[keep], record.hits[keep], len(relevant)))
    print("Usable training lists", {key: len(rows) for key, rows in grouped.items()}, flush=True)
    return grouped


def pack(rows, center, scale):
    size = max(len(row[0]) for row in rows)
    features = np.zeros((len(rows), size, len(center)), dtype="float32")
    scores = np.zeros((len(rows), size), dtype="float32")
    hits = np.zeros((len(rows), size), dtype=bool)
    valid = np.zeros_like(hits)
    ideal = np.zeros(len(rows), dtype="float32")
    for i, (x, base, y, n_relevant) in enumerate(rows):
        features[i, :len(x)] = (x - center) / scale
        scores[i, :len(x)] = base
        hits[i, :len(x)] = y
        valid[i, :len(x)] = True
        ideal[i] = IDEAL[min(n_relevant, 10)]
    return tuple(torch.from_numpy(array) for array in (features, scores, hits, valid, ideal))


def rank_loss(scores, hits, valid, ideal, discounts):
    with torch.no_grad():
        order = scores.masked_fill(~valid, -torch.inf).argsort(dim=1, descending=True, stable=True)
        rank = order.argsort(dim=1)
        impact = (discounts[rank][:, :, None] - discounts[rank][:, None, :]).abs()
        eligible = hits[:, :, None] & ~hits[:, None, :] & valid[:, None, :]
        weight = impact * eligible / ideal[:, None, None]
    gap = scores[:, :, None] - scores[:, None, :]
    return (F.softplus(-gap) * weight).sum(dim=(1, 2)).mean()


def monitor_scores(scores, hits, valid, ideal, discounts):
    order = scores.masked_fill(~valid, -torch.inf).argsort(dim=1, descending=True, stable=True)[:, :10]
    top = (hits & valid).gather(1, order)
    ndcg = ((top * discounts[:top.shape[1]]).sum(dim=1) / ideal).mean().item()
    mrr = (top / torch.arange(1, top.shape[1] + 1)).amax(dim=1).mean().item()
    return {"ndcg_at_10": ndcg, "mrr_at_10": mrr}


def fit(config, builder, bundle, signature):
    torch.manual_seed(221)
    rows = training_lists(config, builder, bundle)
    features = np.vstack([x[0] for x in rows["fit"]])
    center, scale = features.mean(0), features.std(0).clip(.015)
    training = pack(rows["fit"], center, scale)
    evaluation = pack(rows["monitor"], center, scale)
    discounts = F.pad(torch.as_tensor(DISCOUNT, dtype=torch.float32), (0, max(training[0].shape[1], evaluation[0].shape[1])))
    model = nn.Sequential(nn.Linear(len(center), 32), nn.ReLU(), nn.Linear(32, 1))
    nn.init.zeros_(model[-1].weight)
    nn.init.zeros_(model[-1].bias)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.04)
    best, progress = None, []
    x, base, hits, valid, ideal = evaluation
    baseline = monitor_scores(base, hits, valid, ideal, discounts)
    for epoch in range(1, 19):
        for batch in torch.randperm(len(training[0])).split(48):
            vx, prior, relevant, mask, maximum = (value[batch] for value in training)
            optimizer.zero_grad()
            correction = model(vx).squeeze(-1)
            loss = rank_loss(prior + correction, relevant, mask, maximum, discounts)
            (loss + .02 * correction[mask].square().mean()).backward()
            optimizer.step()
        with torch.inference_mode():
            measured = monitor_scores(base + model(x).squeeze(-1), hits, valid, ideal, discounts)
        progress.append({"epoch": epoch, **measured})
        if best is None or measured["ndcg_at_10"] > best[0]["ndcg_at_10"]:
            best = progress[-1], {key: value.detach().clone().numpy() for key, value in model.state_dict().items()}
        if epoch in (1, 6, 12, 18):
            print("Monitor", progress[-1], flush=True)
    np.savez_compressed(MODEL, center=center, scale=scale, **best[1])
    FIT_REPORT.write_text(json.dumps({"input_sha256": signature, "model_sha256": file_hash(MODEL),
                                     "scope": "v3 train catalog, disjoint query families for fit and monitor",
                                     "usable_queries": {key: len(value) for key, value in rows.items()},
                                     "monitor_reference": baseline, "selected": best[0], "curve": progress}, indent=2),
                          encoding="utf-8")
    print("Selected monitor", baseline, best[0], flush=True)


def collect(config, builder, root, params):
    cases, vectors, colors = inputs(config, root)
    data = []
    for case, vector, color in zip(cases, vectors, colors, strict=True):
        relevant = builder.catalog.relevant_ids(case)
        blocked = frozenset(builder.positions[pid] for pid in builder.catalog.excluded_ids(case))
        row = builder.make(case["query_id"], vector, color, blocked, relevant)
        value = (row.features - params["center"]) / params["scale"]
        hidden = np.maximum(value @ params["0.weight"].T + params["0.bias"], 0)
        correction = (hidden @ params["2.weight"].T + params["2.bias"]).ravel()
        data.append((row, correction))
    return data


def first_positions(row, head):
    positions = np.full(row.groups.max() + 1, 10, dtype="int64")
    np.minimum.at(positions, row.groups[head], np.arange(len(head)))
    return positions


def protected_order(row, scores, margin, limit):
    head = row.head.copy()
    first = first_positions(row, head)
    proposals = []
    for slot, item in enumerate(head):
        if first[row.groups[item]] == slot:
            continue
        alternatives = np.flatnonzero((first[row.groups] < slot) & (row.groups != row.groups[item])
                                      & ~np.isin(np.arange(len(row.rows)), head) & (scores > scores[item] + margin))
        if len(alternatives):
            challenger = alternatives[scores[alternatives].argmax()]
            proposals.append((float(DISCOUNT[slot] * (scores[challenger] - scores[item])), slot, challenger))
    used = set()
    for _, slot, challenger in sorted(proposals, reverse=True):
        if challenger in used:
            continue
        head[slot] = challenger
        used.add(challenger)
        if len(used) == limit:
            break
    if not np.array_equal(first, first_positions(row, head)):
        raise ValueError("A protected result changed an attribute group's first position")
    return head


def oracle(row, limit):
    hit = row.hits[row.head]
    if not hit.any():
        return 0.
    first_hit = np.flatnonzero(hit)[0]
    first = first_positions(row, row.head)
    slots = np.arange(len(row.head))
    replaceable = (~hit) & (slots > first_hit) & (first[row.groups[row.head]] < slots)
    supply = row.hits.sum() - hit.sum()
    discounts = DISCOUNT[:len(row.head)]
    return float((discounts[hit].sum() + discounts[replaceable][:min(limit, supply)].sum())
                 / IDEAL[min(10, len(row.relevant))])


def evaluate(data, ids, *, weight=0., margin=0., limit=0, mode="v9"):
    ranked, replacements = [], 0
    for row, correction in data:
        scores = row.reference + weight * correction
        if mode == "protected":
            head = protected_order(row, scores, margin, limit)
        elif mode == "unrestricted":
            head = np.argsort(-scores, kind="stable")[:10]
        else:
            head = row.head
        replacements += bool(np.any(head != row.head))
        ranked.append((ids[row.rows[head]].tolist(), row.relevant))
    return {"metrics": metrics(ranked), "changed_requests": replacements}, ranked


def choose(config, builder, params):
    datasets = {}
    for label, folder in (("v9_500", V9), ("prior300", V10), ("prior400", PRIOR400)):
        datasets[label] = collect(config, builder, folder, params)
        print("Development rows", label, len(datasets[label]), flush=True)
    baseline = {name: evaluate(data, builder.ids)[0] for name, data in datasets.items()}
    trials = []
    for weight, margin, limit in itertools.product((0., .25, .5, 1., 1.5), (0., .1, .25, .5, 1.), (1, 2)):
        policy = {"weight": weight, "margin": margin, "limit": limit, "mode": "protected"}
        scores = {name: evaluate(data, builder.ids, **policy)[0] for name, data in datasets.items()}
        trials.append({"policy": policy, "scores": scores})
    eligible = [r for r in trials if r["policy"]["weight"] and all(
        r["scores"][name]["metrics"]["ndcg_at_10"] > baseline[name]["metrics"]["ndcg_at_10"] + 1e-12
        for name in datasets)]
    best = max(eligible, key=lambda r: min(r["scores"][name]["metrics"]["ndcg_at_10"]
                                          - baseline[name]["metrics"]["ndcg_at_10"] for name in datasets), default=None)
    unrestricted = {name: evaluate(data, builder.ids, weight=1., mode="unrestricted")[0]
                    for name, data in datasets.items()}
    report = {"baseline": baseline, "unrestricted": unrestricted, "protected_trials": trials,
              "passing": len(eligible), "selected": best,
              "protected_oracles": {name: {str(k): float(np.mean([oracle(row, k) for row, _ in data]))
                                           for k in (1, 2, 10)} for name, data in datasets.items()},
              "model_sha256": file_hash(MODEL), "holdout_sha256": file_hash(FOLDER / "freeze.json")}
    SELECTION.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Baseline", baseline, "unrestricted", unrestricted, "bounds", report["protected_oracles"],
          "passing", len(eligible), "selected", best, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "fit", "dev", "test"))
    stage = parser.parse_args().stage
    if stage == "prepare":
        prepare_holdout()
        return
    config = replace(SearchConfig.from_yaml(CONFIG_PATH), image_backend="onnx")
    signature = fingerprint(config)
    bundle = load_baseline(config)
    builder = CandidateLists(config, bundle)
    if stage == "fit":
        fit(config, builder, bundle, signature)
        return
    fitted = json.loads(FIT_REPORT.read_text(encoding="utf-8"))
    if fitted["input_sha256"] != signature or fitted["model_sha256"] != file_hash(MODEL):
        raise ValueError("Ranker model or training inputs have changed")
    with np.load(MODEL, allow_pickle=False) as file:
        params = {key: file[key] for key in file.files}
    if stage == "dev":
        choose(config, builder, params)
        return
    lock = json.loads(SELECTION.read_text(encoding="utf-8"))
    if (not lock["selected"] or lock["model_sha256"] != file_hash(MODEL)
            or lock["holdout_sha256"] != file_hash(FOLDER / "freeze.json")):
        raise ValueError("The independent holdout requires a locked development improvement")
    _, photos, seal = frozen_inputs(config, "test", folder=FOLDER)
    query_vectors(config, "test", photos, seal, folder=FOLDER)
    data = collect(config, builder, FOLDER, params)
    baseline, old = evaluate(data, builder.ids)
    unconstrained, _ = evaluate(data, builder.ids, weight=1., mode="unrestricted")
    selected, new = evaluate(data, builder.ids, **lock["selected"]["policy"])
    selected_metrics = selected["metrics"]
    report = {"baseline": baseline, "unrestricted": unconstrained, "protected": selected,
              "policy": lock["selected"]["policy"], "paired_95pct_vs_v9": intervals(old, new),
              "protected_oracle": float(np.mean([oracle(row, 2) for row, _ in data])),
              "targets_met": selected_metrics["mrr"] >= .55 and selected_metrics["ndcg_at_10"] >= .50,
              "selection_sha256": file_hash(SELECTION)}
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("TEST", report, flush=True)


if __name__ == "__main__":
    main()
