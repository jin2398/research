"""Select joint group ranking on opened v7 data, then evaluate fresh v8 photos."""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import replace
from pathlib import Path

import faiss
import numpy as np

from scripts.experiment_image_ranking_v4 import frozen_inputs, guards, hashes, query_vectors
from scripts.experiment_image_ranking_v5 import intervals
from scripts.experiment_image_ranking_v6 import metrics
from scripts.experiment_image_ranking_v7 import setup
from scripts.prepare_search_v7 import FOLDER as V7
from scripts.prepare_search_v8 import CONFIG_PATH, FOLDER
from scripts.train_image_group_ranking import ARTIFACT
from src.search.auto_evaluation import CatalogLabels
from src.search.clip_faiss import SearchConfig
from src.search.image_group_ranking import GroupEvidence, JointImageRanking
from src.search.review_dataset import file_hash

SELECTION = FOLDER / "selection.json"
REPORT = Path("docs/search_image_joint_v8_20261127.json")


def policies():
    for blend, margin, diversity, protection in itertools.product(
        (.018, .035, .06, .09), (0., .025, .055), (.0, .014, .03), (0, 1, 3, 5)
    ):
        yield {"blend": blend, "margin": margin, "diversity": diversity, "protection": protection}


def load(config):
    products, families, catalog = setup(config)
    directory = config.artifacts_dir
    marker = directory / "image_expanded_ranking.json"
    metadata = json.loads(ARTIFACT.with_suffix(".json").read_text(encoding="utf-8"))
    if metadata["baseline_sha256"] != file_hash(marker) or metadata["model_sha256"] != file_hash(ARTIFACT):
        raise ValueError("Group model artifacts do not match the verified v7 baseline")
    baseline = json.loads(marker.read_text(encoding="utf-8"))["settings"]
    with np.load(ARTIFACT, allow_pickle=False) as saved:
        evidence = GroupEvidence(catalog, baseline)
        return products, families, (evidence, saved["scales"], saved["coefficients"])


def provenance(config):
    root = config.artifacts_dir
    return hashes([Path(__file__), Path("src/search/image_group_ranking.py"),
        Path("src/search/image_attribute_retrieval.py"),
        ARTIFACT, ARTIFACT.with_suffix(".json"), FOLDER / "freeze.json",
        root / "image_expanded_ranking.json", root / "image_pair_ranking.json",
        V7 / "freeze.json"])


def inputs(config, folder, split):
    cases, paths, seal = frozen_inputs(config, split, folder=folder)
    if folder == V7:
        cache = folder / split / "image_inputs.npz"
        record = json.loads(cache.with_suffix(".json").read_text(encoding="utf-8"))
        if record["seal"] != seal or record["cache_sha256"] != file_hash(cache):
            raise ValueError("The opened v7 reference cache is not intact")
        with np.load(cache, allow_pickle=False) as saved:
            return cases, saved["vectors"], saved["colors"]
    vectors, colors = query_vectors(config, split, paths, seal, folder=folder)
    return cases, vectors, colors


def observations(config, folder, split, products, families, model):
    cases, vectors, colors = inputs(config, folder, split)
    evidence, scales, coef = model
    index = faiss.read_index(str(config.artifacts_dir / "products.index"))
    index.hnsw.efSearch = config.ef_search
    ids = np.array([p["product_id"] for p in products])
    offsets = {pid: row for row, pid in enumerate(ids)}
    labels = CatalogLabels(products, families)
    ranker = JointImageRanking(evidence, scales, coef, **next(policies()))
    records = []
    for case, vector, descriptor in zip(cases, vectors, colors, strict=True):
        blocked = frozenset(offsets[pid] for pid in labels.excluded_ids(case))
        pool, _ = evidence.prepare(index, vector[None, :], descriptor, 10, blocked)
        baseline = ids[pool.baseline[:10]].tolist()
        positions = {row: i for i, row in enumerate(pool.rows)}
        records.append((case["query_id"], pool, ranker.group_scores(pool),
                        np.isin(pool.rows, pool.baseline[:10]),
                        [positions.get(row, -1) for row in pool.baseline[:10]],
                        labels.relevant_ids(case), baseline))
    return records, ids


def evaluate(data, ranker):
    records, ids = data
    pairs = []
    for _, pool, scores, members, positions, labels, baseline in records:
        if ranker is None:
            pairs.append((baseline, labels))
        else:
            ranking, _ = ranker.order(pool, scores, members, positions)
            pairs.append((ids[ranking].tolist(), labels))
    return metrics(pairs), pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("dev", "test"))
    args = parser.parse_args()
    config = replace(SearchConfig.from_yaml(CONFIG_PATH), image_backend="onnx")
    signature = provenance(config)
    if args.split == "test":
        lock = json.loads(SELECTION.read_text(encoding="utf-8"))
        if lock["sha256"] != signature or not lock["selected"]:
            raise ValueError("Fresh test requires locked development selection")
    products, families, model = load(config)
    if args.split == "dev":
        sets = {split: observations(config, V7, split, products, families, model)
                for split in ("valid", "test")}
        baseline = {name: evaluate(data, None)[0] for name, data in sets.items()}
        results = []
        for policy in policies():
            ranker = JointImageRanking(*model, **policy)
            grades = {name: evaluate(data, ranker)[0] for name, data in sets.items()}
            results.append({"settings": policy, "metrics": grades})
        passed = [r for r in results if all(guards(r["metrics"][name], baseline[name]) for name in sets)]

        def preference(r):
            gaps = [r["metrics"][name][metric] - baseline[name][metric]
                    for name in sets for metric in ("ndcg_at_10", "mrr")]
            return min(gaps), sum(gaps)

        selected = max(passed, key=preference, default=None)
        SELECTION.write_text(json.dumps({"baseline": baseline, "selected": selected,
            "passing": len(passed), "trials": results, "sha256": signature,
            "development_scope": "Both opened v7 splits; no v8 queries scored when choosing."},
            indent=2), encoding="utf-8")
        print("DEV", baseline, "SELECTED", selected, len(passed), "/", len(results), flush=True)
        return
    data = observations(config, FOLDER, "test", products, families, model)
    policy = lock["selected"]["settings"]
    baseline, old = evaluate(data, None)
    improved, new = evaluate(data, JointImageRanking(*model, **policy))
    result = {"baseline": baseline, "selected": improved, "settings": policy,
              "quality_gate_passed": guards(improved, baseline),
              "targets_met": improved["mrr"] >= .55 and improved["ndcg_at_10"] >= .5,
              "paired_bootstrap_95pct": intervals(old, new),
              "selection_sha256": file_hash(SELECTION),
              "per_query": [{"query_id": row[0], "relevant_count": len(before[1]),
                             "baseline": before[0], "selected": after[0],
                             "baseline_hits": [pid in before[1] for pid in before[0]],
                             "selected_hits": [pid in before[1] for pid in after[0]]}
                            for row, before, after in zip(data[0], old, new, strict=True)]}
    REPORT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("V8 baseline", baseline, flush=True)
    print("V8 test", improved, result["quality_gate_passed"], result["paired_bootstrap_95pct"], flush=True)


if __name__ == "__main__":
    main()
