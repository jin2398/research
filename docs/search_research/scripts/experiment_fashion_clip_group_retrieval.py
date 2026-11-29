"""Use learned FashionCLIP attributes to retrieve additional catalog groups."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from scripts.audit_image_ndcg_paths import SETS
from scripts.evaluate_image_patch_matching import load_baseline
from scripts.experiment_fashion_clip_attribute_rerank import MODEL, RESULT, AttributeHeads
from scripts.experiment_fashion_clip_rerank import FOLDER, Query, bound, collect, ensure_vectors, evaluate, fashion_scores
from scripts.experiment_image_candidate_rescue import inputs
from scripts.experiment_image_ndcg_ranker import CandidateLists
from scripts.prepare_search_v10 import CONFIG_PATH
from src.search.clip_faiss import SearchConfig
from src.search.image_attribute_retrieval import probability
from src.search.review_dataset import file_hash

REPORT = FOLDER / "group_retrieval_selection.json"


def label_evidence(model, counts, rows, vectors, group_codes):
    image = torch.from_numpy(np.stack([vectors[row.source] for row in rows])) * np.sqrt(model.hidden[0].in_features)
    with torch.inference_mode():
        result = model(image)
        marginals = []
        for value, support in zip(result, counts, strict=True):
            estimate = F.log_softmax(value / 1.35, dim=1).clamp_min(-7.).numpy()
            estimate[:, np.asarray(support) == 0] = -7.
            marginals.append(estimate)
    return sum(weight * values[:, group_codes[:, j]]
               for j, (weight, values) in enumerate(zip((.95, .85, .65), marginals, strict=True)))


def expand(builder, base, scores, query_vector, excluded, budget):
    catalog = builder.original.catalog
    original_groups = builder.original.group_for_row[base.representatives]
    order = np.argsort(-scores, kind="stable")
    new_groups = order[~np.isin(order, original_groups)][:budget]
    rows, cosine, groups = [], [], []
    group_ids = original_groups.tolist()
    representatives = base.representatives.tolist()
    for group in new_groups:
        available = [pos for pos in catalog.group_rows[group] if pos not in excluded]
        if not available:
            continue
        positions = np.ascontiguousarray(available, dtype="int64")
        sim = builder.index.reconstruct_batch(positions) @ query_vector
        strongest = np.argsort(-sim, kind="stable")[:8]
        rows.extend(positions[strongest].tolist())
        cosine.extend(sim[strongest].tolist())
        groups.extend([len(group_ids)] * len(strongest))
        group_ids.append(int(group))
        representatives.append(int(positions[strongest[0]]))
    # A shared scorer sees identical baseline products and rankings, plus
    # the new groups. Their visual score comes from the same OpenAI index.
    confidence = np.sqrt(probability(scores[group_ids] / 1.4))
    expanded = Query(base.key, base.source, np.r_[base.candidates, np.asarray(rows, dtype="int64")],
                     np.r_[base.groups, np.asarray(groups, dtype="int64")], np.asarray(representatives),
                     base.head, np.r_[base.prior, cosine], confidence, base.relevant)
    return expanded


def build(config, builder, folder, rows, scores, budget):
    cases, query_vectors, _ = inputs(config, folder)
    by_key = {case["query_id"]: (case, vector) for case, vector in zip(cases, query_vectors, strict=True)}
    expanded = []
    for row, score in zip(rows, scores, strict=True):
        case, vector = by_key[row.key]
        excluded = frozenset(builder.positions[pid] for pid in builder.catalog.excluded_ids(case))
        expanded.append(expand(builder, row, score, vector, excluded, budget))
    return expanded


def main():
    config = SearchConfig.from_yaml(CONFIG_PATH)
    builder = CandidateLists(config, load_baseline(config))
    attribute = json.loads(RESULT.read_text(encoding="utf-8"))
    if file_hash(MODEL) != attribute["model_sha256"]:
        raise ValueError("FashionCLIP attribute weights differ from their recorded model")
    class_counts = attribute["training"]["class_counts"]
    rows_by_fold = {name: collect(config, builder, folder, sample=True) for name, folder in SETS if name != "earlier300"}
    cached = ensure_vectors(config, builder, [row for rows in rows_by_fold.values() for row in rows])
    model = AttributeHeads(len(next(iter(cached.values()))), [len(c) for c in class_counts])
    model.load_state_dict(torch.load(MODEL, map_location="cpu", weights_only=True))
    model.eval()
    baseline = {}
    policies = [{"extra_groups": extra, "attribute_weight": weight, "photo_weight": photo, "limit": cap,
                 "margin": margin, "cap": 10}
                for extra, weight, photo, cap, margin in itertools.product((0, 6, 12), (.25, .60, 1.), (0., 1.),
                                                                           (4, 10), (.015, .06))]
    trials = [{"policy": policy, "scores": {}} for policy in policies]
    bounds = {}
    for name, folder in SETS:
        if name not in rows_by_fold:
            continue
        rows = rows_by_fold[name]
        logits = label_evidence(model, class_counts, rows, cached, builder.original.catalog.group_codes)
        photo = fashion_scores(rows, cached)
        by_budget = {budget: build(config, builder, folder, rows, logits, budget) for budget in (0, 6, 12)}
        bounds[name] = {str(k): bound(value, builder.ids) for k, value in by_budget.items()}
        baseline[name] = evaluate(rows, photo, builder.ids)[0]
        for record in trials:
            p = record["policy"]
            choices = by_budget[p["extra_groups"]]
            blend = []
            for visual, candidates in zip(photo, choices, strict=True):
                # Use the query's mean known photo score for new groups so
                # their separately computed attribute evidence decides entry.
                padded = np.pad(visual, (0, len(candidates.confidence) - len(visual)), constant_values=visual.mean())
                blend.append(p["photo_weight"] * padded + p["attribute_weight"] * candidates.confidence)
            record["scores"][name] = evaluate(choices, blend, builder.ids,
                                               {"weight": 1., "limit": p["limit"], "margin": p["margin"],
                                                "cap": p["cap"]})[0]
        print("Completed extra-group retrieval", name, bounds[name], flush=True)

    def gain(record):
        return min(record["scores"][key]["metrics"]["ndcg_at_10"] - baseline[key]["metrics"]["ndcg_at_10"]
                   for key in baseline)

    best = max([trial for trial in trials if trial["policy"]["extra_groups"]], key=gain)
    recovered = max([trial for trial in trials if trial["policy"]["extra_groups"]], key=lambda trial: (
        sum(value["new_hits"] for value in trial["scores"].values()), gain(trial)))
    result = {"scope": "Previously rated development samples", "baseline": baseline, "bounds": bounds,
              "trials": trials, "best_with_new_groups": best, "most_new_hits": recovered}
    REPORT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("EXTRA GROUPS", best, "most new hits", recovered, flush=True)


if __name__ == "__main__":
    main()
