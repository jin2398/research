"""Measure the NDCG headroom of exact and non-decreasing metric protection."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from scripts.evaluate_image_patch_matching import load_baseline
from scripts.experiment_image_candidate_rescue import inputs
from scripts.experiment_image_group_allocation import FOLDER as EARLIER400
from scripts.experiment_image_ndcg_ranker import DISCOUNT, FOLDER as RECENT400, IDEAL, CandidateLists, first_positions
from scripts.experiment_image_ndcg_ranker import oracle as limited_shortlist_oracle
from scripts.prepare_search_v9 import FOLDER as V9
from scripts.prepare_search_v10 import CONFIG_PATH, FOLDER as V10
from src.search.clip_faiss import SearchConfig
from src.search.review_dataset import file_hash

REPORT = Path("docs/search_image_ndcg_paths_20261127.json")
SETS = (("v9_500", V9), ("earlier300", V10), ("earlier400", EARLIER400), ("recent400", RECENT400))


def bounds(row, relevant_count, available):
    """Return the best binary relevance assignments consistent with each policy."""
    if not relevant_count:
        return (0., 0., 0.)
    hit = row.hits[row.head]
    slots = np.arange(len(row.head))
    anchors = first_positions(row, row.head)[row.groups[row.head]] == slots
    discount = DISCOUNT[:len(row.head)]
    ideal = IDEAL[min(10, relevant_count)]
    free = ~anchors
    present = hit.any()

    # Retain existing products and replace only two originally wrong slots.
    exact_two = (float(discount[hit].sum()) if present else 0.)
    exact_free = exact_two
    if present:
        first_hit = int(np.flatnonzero(hit)[0])
        allowed = free & (slots > first_hit)
        surplus = max(0, available - int(hit.sum()))
        exact_two += discount[allowed & ~hit][:min(2, surplus)].sum()
        # Once duplicate slots can be reassigned, old relevant duplicates
        # can also occupy earlier slots after the unchanged first match.
        exact_free = discount[first_hit] + discount[allowed][:available - 1].sum()

    # Keep all v9 first placements. New groups may appear in originally
    # duplicate slots, so a first relevant item can be added or move up.
    no_loss = discount[anchors & hit].sum() + discount[free][:available - int(present)].sum()
    return tuple(float(value / ideal) for value in (exact_two, exact_free, no_loss))


def evaluate(config, builder, folder):
    cases, vectors, descriptors = inputs(config, folder)
    baseline = 0.
    limits = {name: np.zeros(3) for name in ("shortlist", "expanded", "catalog")}
    misses = Counter()
    for case, vector, descriptor in zip(cases, vectors, descriptors, strict=True):
        relevant = builder.catalog.relevant_ids(case)
        blocked = frozenset(builder.positions[pid] for pid in builder.catalog.excluded_ids(case))
        row = builder.make(case["query_id"], vector, descriptor, blocked, relevant)
        ranked = row.hits[row.head]
        if relevant:
            baseline += (DISCOUNT[:len(row.head)] @ ranked) / IDEAL[min(len(relevant), 10)]
        matched_rows = np.fromiter((builder.positions[pid] for pid in relevant), dtype="int64")
        catalog = len(relevant)
        expanded = int(np.isin(builder.capture.pool.rows, matched_rows).sum())
        shortlist = int(row.hits.sum())
        if not ranked.any():
            misses["queries_without_hit"] += 1
            misses["misses_with_shortlist_match"] += shortlist > 0
            misses["misses_with_expanded_match"] += expanded > 0
        available = {"shortlist": shortlist, "expanded": expanded, "catalog": catalog}
        for name, count in available.items():
            limits[name] += bounds(row, catalog, count)
        if not np.isclose(bounds(row, catalog, shortlist)[0], limited_shortlist_oracle(row, 2)):
            raise ValueError(f"The two-slot bound did not reproduce for {row.id}")
    n = len(cases)
    labels = ("exact_mrr_hit_two_replacements", "exact_mrr_hit_all_duplicate_slots", "no_loss_all_duplicate_slots")
    return {"queries": n, "baseline_ndcg": baseline / n, "misses": dict(misses),
            "oracle_ndcg": {name: dict(zip(labels, values / n, strict=True)) for name, values in limits.items()}}


def main():
    config = SearchConfig.from_yaml(CONFIG_PATH)
    builder = CandidateLists(config, load_baseline(config))
    result = {"scope": "Previously scored catalog queries only; best-case results use labels and are not model scores",
              "index_sha256": file_hash(config.artifacts_dir / "products.index"), "sets": {}}
    for name, folder in SETS:
        measured = evaluate(config, builder, folder)
        result["sets"][name] = measured
        print(name, measured, flush=True)
    REPORT.write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
