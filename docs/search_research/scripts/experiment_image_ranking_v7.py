"""Select expanded image retrieval on validation, then score its frozen test."""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import replace
from pathlib import Path

import faiss

from scripts.experiment_image_ranking_v4 import frozen_inputs, guards, hashes, query_vectors
from scripts.experiment_image_ranking_v5 import intervals
from scripts.experiment_image_ranking_v6 import metrics
from scripts.prepare_search_v7 import CONFIG_PATH, FOLDER
from scripts.run_search_auto_v2 import sources
from scripts.train_image_attribute_classifier import ARTIFACT
from src.search.auto_evaluation import CatalogLabels
from src.search.clip_faiss import SearchConfig
from src.search.image_attribute_retrieval import AttributeCatalog, ExpandedImageRanking
from src.search.image_color_ranking import ImageColorRanking
from src.search.image_final_ranking import load_final_image_ranking
from src.search.review_dataset import file_hash

SELECTION = FOLDER / "selection.json"
REPORT = Path("docs/search_image_expanded_v7_20261126.json")


def setup(config):
    products, families = sources(config)
    color = ImageColorRanking.from_verified_artifact(config.artifacts_dir, products)
    if color is None:
        raise ValueError("Verified v4 color scorer is required")
    baseline = load_final_image_ranking(config.artifacts_dir, products, color.prior)
    if baseline is None:
        raise ValueError("Verified v6 baseline is required")
    return products, families, AttributeCatalog.load(ARTIFACT, config.artifacts_dir, products, color.prior, baseline)


def provenance(config):
    root = config.artifacts_dir
    return hashes([Path(__file__), Path("src/search/image_attribute_retrieval.py"),
        Path("src/search/image_final_ranking.py"), ARTIFACT, ARTIFACT.with_suffix(".json"),
        root / "image_pair_ranking.json", root / "image_color_ranking.json", FOLDER / "freeze.json"])


def settings(conservative):
    grid = ((.02, .04, .08), (5, 7, 8, 9), (0., .18, .34, .5), (.015, .03, .05, .07))
    if not conservative:
        grid = ((.02, .04, .08, .12), (0, 2, 5), (0., .18, .34), (0., .015))
    for blend, protection, confidence, margin in itertools.product(*grid):
        yield {"blend": blend, "protection": protection, "min_confidence": confidence, "margin": margin}


def evaluate(catalog, observations, ids, policy):
    ranker = ExpandedImageRanking(catalog, **policy) if policy is not None else None
    pairs = []
    for case, pool, relevant in observations:
        ranked = ranker.select(pool)[1] if ranker is not None else pool.baseline[:10]
        pairs.append(([ids[row] for row in ranked], relevant))
    return metrics(pairs), pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("valid", "test"))
    parser.add_argument("--conservative", action="store_true",
                        help="On validation only, try protecting more of the current result list")
    args = parser.parse_args()
    config = replace(SearchConfig.from_yaml(CONFIG_PATH), image_backend="onnx")
    sealed = provenance(config)
    if args.split == "test":
        lock = json.loads(SELECTION.read_text(encoding="utf-8"))
        if lock["sha256"] != sealed or lock["selected"] is None:
            raise ValueError("Test requires the locked validation selection")
    products, families, catalog = setup(config)
    files = config.artifacts_dir
    index = faiss.read_index(str(files / "products.index"))
    index.hnsw.efSearch = config.ef_search
    ids = [p["product_id"] for p in products]
    positions = {pid: i for i, pid in enumerate(ids)}
    labels = CatalogLabels(products, families)
    cases, photos, seal = frozen_inputs(config, args.split, folder=FOLDER)
    vectors, descriptors = query_vectors(config, args.split, photos, seal, folder=FOLDER)
    observations = []
    for case, vector, descriptor in zip(cases, vectors, descriptors, strict=True):
        blocked = frozenset(positions[pid] for pid in labels.excluded_ids(case))
        pool = catalog.prepare(index, vector[None, :], descriptor, 20, blocked)
        observations.append((case, pool, labels.relevant_ids(case)))
    baseline, old = evaluate(catalog, observations, ids, None)
    print("CURRENT V6", baseline, flush=True)
    if args.split == "valid":
        trials = []
        for policy in settings(args.conservative):
            improved, _ = evaluate(catalog, observations, ids, policy)
            trials.append({"settings": policy, "metrics": improved})
        passing = [trial for trial in trials if guards(trial["metrics"], baseline)]

        def preference(trial):
            result = trial["metrics"]
            reaches_targets = result["mrr"] >= .55 and result["ndcg_at_10"] >= .5
            gains = [(result[k] - baseline[k]) / baseline[k] for k in ("mrr", "ndcg_at_10", "hit_at_10")]
            return reaches_targets, min(gains), sum(gains)

        chosen = max(passing, key=preference, default=None)
        output = SELECTION if args.conservative else FOLDER / "initial_selection.json"
        output.write_text(json.dumps({"baseline": baseline, "selected": chosen, "sha256": sealed,
                                      "trials": trials, "passing": len(passing),
                                      "selection_rule": "Prefer the official targets, then the largest minimum relative gain across MRR, NDCG and Hit."},
                                     indent=2), encoding="utf-8")
        print("SELECTED", chosen, len(passing), "/", len(trials), flush=True)
        return
    policy = lock["selected"]["settings"]
    improved, new = evaluate(catalog, observations, ids, policy)
    proof = {
        "baseline": baseline, "selected": improved, "settings": policy,
        "quality_gate_passed": guards(improved, baseline),
        "targets_met": improved["mrr"] >= .55 and improved["ndcg_at_10"] >= .50,
        "paired_bootstrap_95pct": intervals(old, new),
        "mean_new_candidates": sum(pool.expanded_rows for _, pool, _ in observations) / len(observations),
        "expanded_pool_hits": sum(any(ids[row] in relevant for row in pool.rows)
                                  for _, pool, relevant in observations),
        "selection_sha256": file_hash(SELECTION),
        "per_query": [{"query_id": case["query_id"], "relevant_count": len(relevant),
                       "baseline": before[0], "selected": after[0], "confidence": pool.confidence,
                       "baseline_hits": [pid in relevant for pid in before[0]],
                       "selected_hits": [pid in relevant for pid in after[0]]}
                      for (case, pool, relevant), before, after in zip(observations, old, new)],
    }
    REPORT.write_text(json.dumps(proof, indent=2), encoding="utf-8")
    print("V7 TEST", improved, proof["quality_gate_passed"], proof["targets_met"],
          proof["paired_bootstrap_95pct"], flush=True)


if __name__ == "__main__":
    main()
