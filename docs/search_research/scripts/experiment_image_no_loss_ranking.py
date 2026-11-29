"""Try the learned NDCG score on duplicate slots without losing any v9 first match."""

from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np

from scripts.audit_image_ndcg_paths import SETS
from scripts.evaluate_image_patch_matching import load_baseline
from scripts.experiment_image_candidate_rescue import inputs
from scripts.experiment_image_ndcg_ranker import DISCOUNT, MODEL, CandidateLists
from scripts.experiment_image_ranking_v6 import metrics
from scripts.prepare_search_v10 import CONFIG_PATH
from src.search.clip_faiss import SearchConfig
from src.search.image_attribute_retrieval import probability
from src.search.image_shortlist_ranking import group_inputs
from src.search.review_dataset import file_hash

REPORT = Path("docs/search_image_no_loss_ranking_20261127.json")


def candidates(config, builder, folder, params):
    cases, vectors, colors = inputs(config, folder)
    ranker = builder.ranker
    joint = ranker.reference
    rows = []
    for case, vector, color in zip(cases, vectors, colors, strict=True):
        relevant = builder.catalog.relevant_ids(case)
        blocked = frozenset(builder.positions[pid] for pid in builder.catalog.excluded_ids(case))
        baseline = builder.make(case["query_id"], vector, color, blocked, relevant)
        pool, groups = builder.capture.pool, builder.capture.groups
        group_features = group_inputs(pool)
        raw = (pool.features / joint.scales) @ joint.coefficients
        expected = .75 * ranker.model.posterior(group_features) + .25 * probability(raw / 1.5)
        affinity = expected[pool.groups]
        prior = 16 * (pool.cosine + ranker.weight * np.sqrt(affinity))
        features = np.column_stack((pool.cosine, pool.cosine - pool.cosine.max(), np.sqrt(affinity),
                                    np.log(affinity.clip(1e-8)), prior,
                                    np.log1p(builder.group_sizes[groups[pool.groups]]), group_features[pool.groups]))
        positions = {pid: i for i, pid in enumerate(pool.rows)}
        known = np.array([positions[pid] for pid in baseline.rows])
        if not np.allclose(features[known], baseline.features):
            raise ValueError("Expanded-pool features differ from verified shortlist features")
        value = (features - params["center"]) / params["scale"]
        hidden = np.maximum(value @ params["0.weight"].T + params["0.bias"], 0)
        learned = (hidden @ params["2.weight"].T + params["2.bias"]).ravel()
        head = known[baseline.head]
        _, first = np.unique(pool.groups[head], return_index=True)
        duplicate = np.setdiff1d(np.arange(len(head)), first)
        eligible = ~np.isin(np.arange(len(pool.rows)), head)
        shortlisted = np.isin(np.arange(len(pool.rows)), known)
        rows.append((pool, head, duplicate, eligible, shortlisted, prior, learned, relevant))
    return rows


def rank(pool, head, duplicate, eligible, shortlisted, scores, *, limit, margin, candidate_scope):
    if candidate_scope == "shortlist":
        eligible = eligible & shortlisted
    order = np.argsort(-scores, kind="stable")
    result = head.copy()
    used = set()
    # Earlier slots carry more NDCG weight. Select the largest discounted
    # estimated gain among remaining duplicate positions at each step.
    remaining = list(duplicate)
    for _ in range(limit):
        best = None
        for slot in remaining:
            current = head[slot]
            allowed = eligible & (pool.groups != pool.groups[current]) & (scores > scores[current] + margin)
            for contender in order[allowed[order]]:
                if contender in used:
                    continue
                gain = DISCOUNT[slot] * (scores[contender] - scores[current])
                if best is None or gain > best[0]:
                    best = (gain, slot, contender)
                break
        if best is None:
            break
        _, slot, contender = best
        result[slot] = contender
        used.add(contender)
        remaining.remove(slot)
    return result


def first_match(ranked, relevant):
    return next((i for i, pid in enumerate(ranked, 1) if pid in relevant), 11)


def evaluate(data, ids, *, weight=0., limit=0, margin=0., candidate_scope="shortlist"):
    pairs, changed, better_first, recovered = [], 0, 0, 0
    for pool, head, duplicate, eligible, shortlisted, prior, learned, relevant in data:
        updated = rank(pool, head, duplicate, eligible, shortlisted, prior + weight * learned,
                       limit=limit, margin=margin, candidate_scope=candidate_scope)
        old_ids, new_ids = ids[pool.rows[head]].tolist(), ids[pool.rows[updated]].tolist()
        old_rank, new_rank = first_match(old_ids, relevant), first_match(new_ids, relevant)
        if new_rank > old_rank:
            raise ValueError("A protected first relevant position dropped")
        changed += old_ids != new_ids
        better_first += new_rank < old_rank
        recovered += old_rank == 11 and new_rank < 11
        pairs.append((new_ids, relevant))
    return {"metrics": metrics(pairs), "changed_requests": changed, "better_first_match": better_first,
            "new_hits": recovered}


def main():
    config = SearchConfig.from_yaml(CONFIG_PATH)
    builder = CandidateLists(config, load_baseline(config))
    with np.load(MODEL, allow_pickle=False) as saved:
        params = {key: saved[key] for key in saved.files}
    policies = [{"weight": weight, "limit": slots, "margin": margin, "candidate_scope": scope}
                for weight, slots, margin, scope in itertools.product((.5, 1.), (1, 2, 4), (.25, .75),
                                                                      ("shortlist", "expanded"))]
    trials = [{"policy": policy, "scores": {}} for policy in policies]
    baseline = {}
    for name, folder in SETS:
        data = candidates(config, builder, folder, params)
        baseline[name] = evaluate(data, builder.ids)
        for record in trials:
            record["scores"][name] = evaluate(data, builder.ids, **record["policy"])
        print("Finished", name, len(data), flush=True)

    def gain(record):
        return min(record["scores"][name]["metrics"]["ndcg_at_10"] - baseline[name]["metrics"]["ndcg_at_10"]
                   for name in baseline)

    chosen = max(trials, key=gain)
    output = {"scope": "Exploratory comparison on already-scored photo sets; no independent test",
              "model_sha256": file_hash(MODEL), "baseline": baseline, "settings": len(trials),
              "all_sets_improved": sum(gain(row) > 0 for row in trials), "best_robust": chosen, "trials": trials}
    REPORT.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print("Selected", chosen, "lowest NDCG improvement", gain(chosen), flush=True)


if __name__ == "__main__":
    main()
