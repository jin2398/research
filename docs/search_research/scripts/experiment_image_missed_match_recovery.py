"""Learn whether an expanded candidate should replace a v9 duplicate slot."""

from __future__ import annotations

import argparse
import itertools
import json
import random
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from scripts.audit_image_ndcg_paths import SETS
from scripts.evaluate_image_patch_matching import load_baseline
from scripts.experiment_image_candidate_rescue import inputs
from scripts.experiment_image_ndcg_ranker import DISCOUNT, IDEAL, CandidateLists
from scripts.experiment_image_no_loss_ranking import first_match
from scripts.experiment_image_ranking_v4 import frozen_inputs, hashes, query_vectors
from scripts.experiment_image_ranking_v5 import intervals
from scripts.experiment_image_ranking_v6 import metrics
from scripts.prepare_search_v3 import family_split
from scripts.prepare_search_v7 import FOLDER as V7
from scripts.prepare_search_v7 import PRIOR_PATHS, V6, freeze
from scripts.prepare_search_v8 import FOLDER as V8
from scripts.prepare_search_v10 import CONFIG_PATH
from src.search.clip_faiss import SearchConfig
from src.search.image_attribute_retrieval import probability
from src.search.image_color_prior import describe_color
from src.search.image_shortlist_ranking import group_inputs
from src.search.review_dataset import file_hash

FOLDER = Path("data/search_eval/image_missed_match_recovery_20261127")
MODEL = FOLDER / "model.npz"
FIT = FOLDER / "fit.json"
SELECTION = FOLDER / "selection.json"
REPORT = Path("docs/search_image_missed_match_recovery_20261127.json")


@dataclass
class Swaps:
    head: np.ndarray
    slots: np.ndarray
    challengers: np.ndarray
    features: np.ndarray
    priority: np.ndarray
    labels: np.ndarray
    relevant: set[str]
    baseline_hit: bool


def prepare():
    prior = (V6 / "test/queries.jsonl", V7 / "valid/queries.jsonl", V7 / "test/queries.jsonl",
             V8 / "test/queries.jsonl", *(root / "test/queries.jsonl" for _, root in SETS))
    freeze(FOLDER, {"test": 400}, (*PRIOR_PATHS, *prior), "missrecover-image-catalog-20261127",
           partition_map={"valid": "test", "test": "test"})


def offers(builder, baseline, *, permitted=None):
    pool, exact_groups = builder.capture.pool, builder.capture.groups
    joint = builder.ranker.reference
    grouped = group_inputs(pool)
    logits = (pool.features / joint.scales) @ joint.coefficients
    affinity = .75 * builder.ranker.model.posterior(grouped) + .25 * probability(logits / 1.5)
    positions = {row: i for i, row in enumerate(pool.rows)}
    head = baseline.rows[baseline.head]
    head_groups = pool.groups[[positions[row] for row in head]]
    represented, first = np.unique(head_groups, return_index=True)
    duplicate = np.setdiff1d(np.arange(len(head)), first)

    # Consider only groups missing from the existing top ten. This makes
    # the model learn to rescue an omitted match, rather than pad a hit.
    eligible = ~np.isin(pool.groups, represented)
    if permitted is not None:
        eligible &= permitted[pool.rows]
        duplicate = duplicate[permitted[head[duplicate]]]
    by_similarity = np.argsort(-pool.cosine, kind="stable")
    options = by_similarity[eligible[by_similarity]]
    _, unique = np.unique(pool.groups[options], return_index=True)
    representatives = options[np.sort(unique)]
    new_offsets = np.tile(representatives, len(duplicate))
    slots = np.repeat(duplicate, len(representatives))
    challengers = pool.rows[new_offsets]
    head_hits = np.isin(head, [builder.positions[pid] for pid in baseline.relevant])
    if not len(challengers):
        return Swaps(head, slots, challengers, np.empty((0, 0), dtype="float32"), np.empty(0),
                     np.empty(0, dtype="int64"), baseline.relevant, bool(head_hits.any()))

    chosen_group = pool.groups[new_offsets]
    displaced_group = head_groups[slots]
    attributes = np.column_stack((grouped, np.sqrt(affinity), np.log(affinity.clip(1e-8)),
                                  np.log1p(builder.group_sizes[exact_groups]), logits - logits.max()))
    signal = attributes[chosen_group]
    old_signal = attributes[displaced_group]
    nearest = pool.cosine.max()
    old_similarity = pool.cosine[[positions[row] for row in head[slots]]]
    new_similarity = pool.cosine[new_offsets]
    context = np.tile((affinity.max(), affinity[represented].sum(), affinity[head_groups[0]],
                       len(represented) / 10), (len(slots), 1))
    features = np.column_stack((signal, old_signal, signal - old_signal, new_similarity - nearest,
                                new_similarity - old_similarity, DISCOUNT[slots], context)).astype("float32")
    priority = new_similarity + .22 * np.sqrt(affinity[chosen_group])
    hit = np.isin(challengers, [builder.positions[pid] for pid in baseline.relevant])
    labels = 1 + hit.astype("int64") - head_hits[slots]
    return Swaps(head, slots, challengers, features, priority, labels, baseline.relevant, bool(head_hits.any()))


def make(builder, case, vector, color, permitted=None):
    relevant = builder.catalog.relevant_ids(case)
    blocked = frozenset(builder.positions[pid] for pid in builder.catalog.excluded_ids(case))
    baseline = builder.make(case["query_id"], vector, color, blocked, relevant)
    return offers(builder, baseline, permitted=permitted)


def training(config, builder, products, families):
    grouped = {}
    allowed = np.array([family_split(families[pid]) == "train" for pid in builder.ids])
    for row in np.flatnonzero(allowed):
        grouped.setdefault(families[builder.ids[row]], []).append(int(row))
    rng = random.Random(933281)
    shuffled = sorted(grouped)
    rng.shuffle(shuffled)
    cut = len(shuffled) * 4 // 5
    pool = {"fit": rng.sample(shuffled[:cut], 3100), "monitor": rng.sample(shuffled[cut:], 650)}
    sources = [(split, family, rng.choice(grouped[family])) for split, values in pool.items() for family in values]

    def color(source):
        pid = builder.ids[source[2]]
        with Image.open(config.image_root / pid[:3] / f"{pid}.jpg") as photo, photo.convert("RGB") as rgb:
            return describe_color(rgb)

    datasets = {name: [] for name in pool}
    with ThreadPoolExecutor(max_workers=4) as workers:
        for i, ((split, family, row), descriptor) in enumerate(zip(sources, workers.map(color, sources), strict=True), 1):
            p = products[row]
            case = {"query_id": builder.ids[row], "conditions": {"category": p["category_small"], "color": p["color"],
                                                                 "pattern": p["pattern"]},
                    "source_product_code": family, "exclude_source_family": True}
            record = make(builder, case, builder.index.reconstruct(row), descriptor, allowed)
            if len(record.labels):
                datasets[split].append(record)
            if i % 1250 == 0:
                print("Mined training photos", i, "/", len(sources), flush=True)
    return datasets


def training_samples(data):
    features, labels, weights = [], [], []
    for row in data:
        order = np.argsort(-row.priority, kind="stable")
        kept = np.concatenate([order[row.labels[order] == target][:count] for target, count in ((0, 12), (1, 24), (2, 12))])
        features.append(row.features[kept])
        labels.append(row.labels[kept])
        # Use the same discount used by NDCG and balance queries with
        # many candidate groups against those with only a few proposals.
        weights.append(DISCOUNT[row.slots[kept]] / len(kept))
    return np.vstack(features), np.concatenate(labels), np.concatenate(weights).astype("float32")


def predictions(params, rows):
    output = []
    for row in rows:
        if len(row.features):
            x = (row.features - params["center"]) / params["scale"]
            hidden = np.maximum(x @ params["0.weight"].T + params["0.bias"], 0.)
            logits = hidden @ params["2.weight"].T + params["2.bias"]
            exponent = np.exp(logits - logits.max(axis=1, keepdims=True))
            output.append(exponent / exponent.sum(axis=1, keepdims=True))
        else:
            output.append(np.empty((0, 3)))
    return output


def pick(row, probs, *, min_gain, margin, loss_weight):
    score = probs[:, 2] - loss_weight * probs[:, 0]
    allowed = np.flatnonzero((probs[:, 2] >= min_gain) & (score >= margin))
    if not len(allowed):
        return None
    return int(allowed[np.argmax(score[allowed] * DISCOUNT[row.slots[allowed]])])


def monitor(rows, probs):
    delta, saved = 0., 0
    for row, p in zip(rows, probs, strict=True):
        proposal = pick(row, p, min_gain=.15, margin=.05, loss_weight=1.5)
        if proposal is not None:
            gain = row.labels[proposal] - 1
            ideal = IDEAL[max(1, min(10, len(row.relevant)))]
            delta += gain * DISCOUNT[row.slots[proposal]] / ideal
            saved += gain > 0 and not row.baseline_hit
    return {"ndcg_delta": float(delta / len(rows)), "new_hits": int(saved)}


def fit(config, builder, bundle, signature):
    torch.manual_seed(927)
    data = training(config, builder, *bundle[:2])
    x, targets, importance = training_samples(data["fit"])
    center, scale = x.mean(0), x.std(0).clip(.025)
    x, targets, importance = map(torch.as_tensor, ((x-center)/scale, targets, importance))
    model = nn.Sequential(nn.Linear(len(center), 48), nn.ReLU(), nn.Linear(48, 3))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0014, weight_decay=.03)
    weights = torch.tensor([1.10, .72, 1.35])
    best, history = None, []
    profile = {key: {"queries_with_swaps": len(rows), "missed_queries_with_positive_swap": sum(
        not row.baseline_hit and bool((row.labels == 2).any()) for row in rows)} for key, rows in data.items()}
    print("Training and monitor opportunities", profile, flush=True)
    for epoch in range(1, 25):
        for sample in torch.randperm(len(x)).split(256):
            optimizer.zero_grad()
            loss = F.cross_entropy(model(x[sample]), targets[sample], weight=weights, reduction="none")
            ((loss * importance[sample]).sum() / importance[sample].sum()).backward()
            optimizer.step()
        params = {key: v.detach().numpy().copy() for key, v in model.state_dict().items()}
        params.update(center=center, scale=scale)
        status = {"epoch": epoch, **monitor(data["monitor"], predictions(params, data["monitor"]))}
        history.append(status)
        if best is None or status["ndcg_delta"] > best[0]["ndcg_delta"]:
            best = status, params
        if epoch in (1, 8, 16, 24):
            print("Monitor", status, flush=True)
    np.savez_compressed(MODEL, **best[1])
    FIT.write_text(json.dumps({"source_sha256": signature, "model_sha256": file_hash(MODEL),
                              "profile": profile, "sampled_pairs": len(x), "selected": best[0],
                              "curve": history}, indent=2), encoding="utf-8")
    print("Selected fit", best[0], flush=True)


def collect(config, builder, folder):
    cases, vectors, colors = inputs(config, folder)
    return [make(builder, case, vector, color) for case, vector, color in zip(cases, vectors, colors, strict=True)]


def evaluate(rows, probs, ids, policy=None):
    pairs, recovered, losses, swaps, eligible_misses = [], 0, 0, 0, 0
    for row, p in zip(rows, probs, strict=True):
        result = row.head.copy()
        choice = pick(row, p, **policy) if policy is not None else None
        eligible_misses += not row.baseline_hit and bool((row.labels == 2).any())
        if choice is not None:
            result[row.slots[choice]] = row.challengers[choice]
            swaps += 1
            losses += row.labels[choice] == 0
        before, after = ids[row.head].tolist(), ids[result].tolist()
        old = first_match(before, row.relevant)
        new = first_match(after, row.relevant)
        if new > old:
            raise ValueError("The first valid v9 result was lost")
        recovered += old == 11 and new < 11
        pairs.append((after, row.relevant))
    return {"metrics": metrics(pairs), "swaps": int(swaps), "new_hits": int(recovered),
            "worse_relevance_swaps": int(losses), "recoverable_misses": int(eligible_misses)}, pairs


def development(config, builder, params, signature):
    policies = [dict(min_gain=minimum, margin=margin, loss_weight=weight)
                for minimum, margin, weight in itertools.product((.08, .16, .25, .40), (.02, .06, .12, .2), (1., 1.5))]
    trials = [{"policy": policy, "scores": {}} for policy in policies]
    baseline = {}
    for name, root in SETS:
        rows = collect(config, builder, root)
        probs = predictions(params, rows)
        baseline[name] = evaluate(rows, probs, builder.ids)[0]
        for trial in trials:
            trial["scores"][name] = evaluate(rows, probs, builder.ids, trial["policy"])[0]
        print("Scored", name, len(rows), "rescuable missed queries", baseline[name]["recoverable_misses"], flush=True)

    def gain(trial):
        return min(trial["scores"][name]["metrics"]["ndcg_at_10"] - baseline[name]["metrics"]["ndcg_at_10"]
                   for name in baseline)

    passed = [trial for trial in trials if gain(trial) > 0 and all(value["new_hits"] for value in trial["scores"].values())]
    selected = max(passed, key=gain, default=None)
    result = {"scope": "Previously scored catalog sets", "baseline": baseline, "trials": trials,
              "passing": len(passed), "selected": selected, "best_even_if_failed": max(trials, key=gain),
              "model_sha256": file_hash(MODEL), "source_sha256": signature}
    SELECTION.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("Development", "passing", len(passed), "selected", selected, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "fit", "dev", "test"))
    stage = parser.parse_args().stage
    if stage == "prepare":
        prepare()
        return
    config = replace(SearchConfig.from_yaml(CONFIG_PATH), image_backend="onnx")
    bundle = load_baseline(config)
    builder = CandidateLists(config, bundle)
    signature = hashes([Path(__file__), CONFIG_PATH, FOLDER / "freeze.json",
                        config.artifacts_dir / "products.index", config.artifacts_dir / "products.jsonl",
                        config.artifacts_dir / "image_shortlist_ranking.json", *(x / "freeze.json" for _, x in SETS)])
    if stage == "fit":
        fit(config, builder, bundle, signature)
        return
    record = json.loads(FIT.read_text(encoding="utf-8"))
    if record["source_sha256"] != signature or record["model_sha256"] != file_hash(MODEL):
        raise ValueError("The trained ranker's data or source changed")
    with np.load(MODEL, allow_pickle=False) as file:
        params = {key: file[key] for key in file.files}
    if stage == "dev":
        development(config, builder, params, signature)
        return
    lock = json.loads(SELECTION.read_text(encoding="utf-8"))
    if (not lock["selected"] or lock["source_sha256"] != signature or lock["model_sha256"] != file_hash(MODEL)):
        raise ValueError("Independent test requires an unchanged passing development selection")
    _, photos, seal = frozen_inputs(config, "test", folder=FOLDER)
    query_vectors(config, "test", photos, seal, folder=FOLDER)
    rows = collect(config, builder, FOLDER)
    probs = predictions(params, rows)
    old, old_ranks = evaluate(rows, probs, builder.ids)
    new, new_ranks = evaluate(rows, probs, builder.ids, lock["selected"]["policy"])
    result = {"baseline": old, "selected": new, "policy": lock["selected"]["policy"],
              "paired_95pct": intervals(old_ranks, new_ranks),
              "targets_met": new["metrics"]["mrr"] >= .55 and new["metrics"]["ndcg_at_10"] >= .50,
              "selection_sha256": file_hash(SELECTION)}
    REPORT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("Independent test", result, flush=True)


if __name__ == "__main__":
    main()
