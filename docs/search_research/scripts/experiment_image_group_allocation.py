"""Allocate top-ten slots using confidence in the image's attribute groups."""

from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np

from scripts.evaluate_image_patch_matching import load_baseline
from scripts.experiment_image_candidate_rescue import SELECTION as RESCUE_SELECTION
from scripts.experiment_image_candidate_rescue import observe, swap_duplicates
from scripts.experiment_image_ranking_v4 import frozen_inputs, hashes, query_vectors
from scripts.experiment_image_ranking_v5 import intervals
from scripts.experiment_image_ranking_v6 import metrics
from scripts.prepare_search_v7 import FOLDER as V7
from scripts.prepare_search_v7 import PRIOR_PATHS, V6, freeze
from scripts.prepare_search_v8 import FOLDER as V8
from scripts.prepare_search_v9 import FOLDER as V9
from scripts.prepare_search_v10 import CONFIG_PATH, FOLDER as V10
from src.search.clip_faiss import SearchConfig
from src.search.review_dataset import file_hash

FOLDER = Path("data/search_eval/image_group_allocation_20261127")
SELECTION = FOLDER / "selection.json"
REPORT = Path("docs/search_image_group_allocation_20261127.json")
SELECTOR = ("groups", 12)
DISCOUNT = np.r_[0., np.cumsum(1 / np.log2(np.arange(2, 12)))]


def prepare_holdout():
    used = (V6 / "test/queries.jsonl", V7 / "valid/queries.jsonl", V7 / "test/queries.jsonl",
            *(folder / "test/queries.jsonl" for folder in (V8, V9, V10)))
    freeze(FOLDER, {"test": 400}, (*PRIOR_PATHS, *used), "allocation-image-catalog-20261127",
           partition_map={"valid": "test", "test": "test"})


def provenance(config):
    directory = config.artifacts_dir
    return hashes([Path(__file__), Path("scripts/experiment_image_candidate_rescue.py"), RESCUE_SELECTION,
                   directory / "image_shortlist_ranking.json", directory / "products.index",
                   Path("src/search/image_shortlist_ranking.py"),
                   *(folder / "freeze.json" for folder in (V8, V9, V10, FOLDER))])


def score_vector(row, normalization, boost):
    view = row.selectors[SELECTOR]
    ideal = DISCOUNT[row.group_sizes.clip(1, 10)]
    gain = view.expected / ideal ** normalization
    return view.cosine + boost * np.sqrt(gain[view.groups])


def allocate(row, values, anchor_count, repeated_limit):
    view = row.selectors[SELECTOR]
    original = row.baseline[:10]
    anchors = original[:anchor_count]
    kept = set(anchors)
    row_groups = dict(zip(view.rows, view.groups, strict=True))
    counts = Counter(row_groups[pid] for pid in anchors)
    results = list(anchors)
    ordered = view.rows[np.argsort(-values, kind="stable")]
    for item in ordered:
        group = row_groups[item]
        if item in kept or counts[group] >= repeated_limit:
            continue
        results.append(item)
        counts[group] += 1
        if len(results) == len(original):
            break
    if len(results) < len(original):
        results.extend(item for item in original if item not in results)
    return np.array(results[:len(original)])


def allocate_anchored(row, values, base, group_cap):
    """Keep each group's first result at its position while selecting duplicates."""
    view = row.selectors[SELECTOR]
    positions = {pid: i for i, pid in enumerate(view.rows)}
    offsets = np.array([positions[pid] for pid in base])
    groups = view.groups[offsets]
    _, first = np.unique(groups, return_index=True)
    slots = np.flatnonzero(~np.isin(np.arange(len(base)), first))
    counts = np.bincount(groups, minlength=len(view.expected))
    available = ~np.isin(view.rows, base)
    result = base.copy()
    for slot in slots:
        current = offsets[slot]
        group = groups[slot]
        candidate = np.flatnonzero(available & (counts[view.groups] < group_cap)
                                   & (view.groups != group) & (values > values[current]))
        if not len(candidate):
            continue
        best = candidate[values[candidate].argmax()]
        result[slot] = view.rows[best]
        available[best] = False
        counts[group] -= 1
        counts[view.groups[best]] += 1
    return result


def supported(row, *, threshold, agreement):
    view = row.selectors[SELECTOR]
    group = int(view.expected.argmax())
    if view.expected[group] < threshold:
        return False
    if not agreement:
        return True
    first = view.groups[view.rows == row.baseline[0]]
    return bool(len(first) and first[0] == group)


def evaluate(data, rescue, policies):
    rows, ids = data
    original = [row.baseline[:10] for row in rows]
    baseline = [(ids[selected].tolist(), row.relevant) for selected, row in zip(original, rows, strict=True)]
    conservative = [swap_duplicates(row, SELECTOR, rescue) for row in rows]
    conservative_score = [(ids[selected].tolist(), row.relevant)
                          for selected, row in zip(conservative, rows, strict=True)]
    def selector(p):
        return (p["normalization"], p["boost"], p["anchors"], p["group_cap"],
                p["strategy"], p["fallback"] if p["strategy"] == "anchored" else "v9")

    settings = {selector(p) for p in policies}
    gates = {(p["threshold"], p["agreement"]) for p in policies}
    expansions = {}
    for key in sorted(settings):
        normalization, boost, anchors, cap, strategy, candidate_base = key
        if strategy == "anchored":
            base = conservative if candidate_base == "protected" else original
            expansions[key] = [allocate_anchored(row, score_vector(row, normalization, boost), selected, cap)
                               for row, selected in zip(rows, base, strict=True)]
        else:
            expansions[key] = [allocate(row, score_vector(row, normalization, boost), anchors, cap) for row in rows]
    decisions = {gate: [supported(row, threshold=gate[0], agreement=gate[1]) for row in rows] for gate in gates}
    results = []
    for policy in policies:
        aggressive = expansions[selector(policy)]
        apply = decisions[(policy["threshold"], policy["agreement"])]
        fallback = conservative if policy["fallback"] == "protected" else original
        pairs = [(ids[advanced if accept else current].tolist(), row.relevant)
                 for row, advanced, current, accept in zip(rows, aggressive, fallback, apply, strict=True)]
        results.append((metrics(pairs), sum(apply), pairs if len(policies) == 1 else None))
    return metrics(baseline), metrics(conservative_score), baseline, results


def policy_grid(strategy):
    if strategy == "anchored":
        for normalization, boost, cap, threshold, agreement, fallback in itertools.product(
                (0., .6, 1.), (.35, .65, 1.), (5, 10), (.20, .42, .65), (True, False), ("v9", "protected")):
            yield {"strategy": strategy, "normalization": normalization, "boost": boost, "anchors": 0,
                   "group_cap": cap, "threshold": threshold, "agreement": agreement, "fallback": fallback}
        return
    for normalization, boost, anchors, cap, threshold, agreement, fallback in itertools.product(
            (0., .6), (.34, .52, .75), (1, 3), (5, 10), (.36, .50, .65, .78), (True, False),
            ("v9", "protected")):
        yield {"strategy": strategy, "normalization": normalization, "boost": boost, "anchors": anchors, "group_cap": cap,
               "threshold": threshold, "agreement": agreement, "fallback": fallback}


def passes(current, baseline, protected):
    return (current["ndcg_at_10"] > max(baseline["ndcg_at_10"], protected["ndcg_at_10"])
            and current["mrr"] >= baseline["mrr"] - 1e-12
            and current["hit_at_10"] >= baseline["hit_at_10"] - 1e-12)


def select(config, bundle, rescue, fingerprint, strategy):
    policies = list(policy_grid(strategy))
    baselines, protected, outputs = {}, {}, {}
    for name, folder in (("v8", V8), ("v9", V9), ("prior300", V10)):
        dataset = observe(config, folder, *bundle, selectors=(SELECTOR,))
        baselines[name], protected[name], _, outputs[name] = evaluate(dataset, rescue, policies)
        print("DEV", name, "v9", baselines[name], "protected", protected[name], flush=True)
    trials = []
    for i, policy in enumerate(policies):
        trials.append({"policy": policy, "metrics": {name: outputs[name][i][0] for name in baselines},
                       "activated_queries": {name: outputs[name][i][1] for name in baselines}})
    eligible = [trial for trial in trials if all(passes(trial["metrics"][name], baselines[name], protected[name])
                                                for name in baselines)]

    def gain(trial):
        changes = [trial["metrics"][name]["ndcg_at_10"] - protected[name]["ndcg_at_10"] for name in baselines]
        return min(changes), sum(changes)

    best = max(eligible, key=gain, default=None)
    SELECTION.write_text(json.dumps({"baselines": baselines, "protected": protected, "passed": len(eligible),
                                     "selected": best, "source_sha256": fingerprint, "trials": trials}, indent=2),
                         encoding="utf-8")
    print("SELECTED", len(eligible), "/", len(trials), best, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("prepare", "dev", "test"))
    parser.add_argument("--strategy", choices=("free", "anchored"), default="free")
    args = parser.parse_args()
    if args.split == "prepare":
        prepare_holdout()
        return
    config = replace(SearchConfig.from_yaml(CONFIG_PATH), image_backend="onnx")
    fingerprint = provenance(config)
    bundle = load_baseline(config)
    rescue = json.loads(RESCUE_SELECTION.read_text(encoding="utf-8"))["selected"]["policy"]
    if args.split == "dev":
        select(config, bundle, rescue, fingerprint, args.strategy)
        return
    lock = json.loads(SELECTION.read_text(encoding="utf-8"))
    if lock["source_sha256"] != fingerprint or not lock["selected"]:
        raise ValueError("New holdout requires an unchanged passing development selection")
    policy = lock["selected"]["policy"]
    _, photos, seal = frozen_inputs(config, "test", folder=FOLDER)
    query_vectors(config, "test", photos, seal, folder=FOLDER)
    data = observe(config, FOLDER, *bundle, selectors=(SELECTOR,))
    baseline, protected, old, results = evaluate(data, rescue, [policy])
    selected, activated, new = results[0]
    report = {"baseline": baseline, "protected": protected, "selected": selected,
              "policy": policy, "activated": activated, "quality_gate_passed": passes(selected, baseline, protected),
              "targets_met": selected["mrr"] >= .55 and selected["ndcg_at_10"] >= .50,
              "paired_bootstrap_95pct": intervals(old, new), "selection_sha256": file_hash(SELECTION),
              "query_ids": [row.query_id for row in data[0]]}
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("TEST", report | {"query_ids": len(report["query_ids"])}, flush=True)


if __name__ == "__main__":
    main()
