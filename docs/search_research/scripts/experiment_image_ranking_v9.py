"""Choose a shortlist re-ranker on opened sets and verify it on a fresh set."""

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
from scripts.experiment_image_ranking_v8 import load
from scripts.prepare_search_v7 import FOLDER as V7
from scripts.prepare_search_v8 import FOLDER as V8
from scripts.prepare_search_v9 import CONFIG_PATH, FOLDER
from scripts.train_image_shortlist_ranking import ARTIFACT
from src.search.auto_evaluation import CatalogLabels
from src.search.clip_faiss import SearchConfig
from src.search.image_group_ranking import JointImageRanking
from src.search.image_shortlist_ranking import GroupProbability, ShortlistRanking
from src.search.review_dataset import file_hash

SELECTION = FOLDER / "selection.json"
REPORT = Path("docs/search_image_shortlist_v9_20261127.json")


def settings():
    for weight, coverage, reserve, penalty in itertools.product(
        (.07, .13, .22), (0., .03, .065), (0, 1, 3, 5), (.0, .018, .035)
    ):
        yield {"weight": weight, "coverage": coverage, "reserve": reserve,
               "concentration": penalty, "extra_groups": 4}


def components(config):
    products, families, model = load(config)
    marker = config.artifacts_dir / "image_joint_ranking.json"
    calibration = json.loads(ARTIFACT.with_suffix(".json").read_text(encoding="utf-8"))
    if calibration["baseline_sha256"] != file_hash(marker) or calibration["model_sha256"] != file_hash(ARTIFACT):
        raise ValueError("Shortlist model was trained against a different baseline")
    reference = JointImageRanking(*model, **json.loads(marker.read_text())["settings"])
    with np.load(ARTIFACT, allow_pickle=False) as saved:
        return products, families, reference, GroupProbability(saved)


def provenance(config):
    directory = config.artifacts_dir
    paths = [Path(__file__), Path("src/search/image_shortlist_ranking.py"),
        Path("src/search/image_group_ranking.py"), ARTIFACT, ARTIFACT.with_suffix(".json"),
        directory / "image_joint_ranking.json", directory / "image_expanded_ranking.json",
        *(folder / "freeze.json" for folder in (V7, V8, FOLDER))]
    return hashes(paths)


def observe(config, folder, products, families, reference, model):
    cases, photos, seal = frozen_inputs(config, "test", folder=folder)
    if folder == FOLDER:
        vectors, colors = query_vectors(config, "test", photos, seal, folder=folder)
    else:
        path = folder / "test/image_inputs.npz"
        saved = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if saved["seal"] != seal or saved["cache_sha256"] != file_hash(path):
            raise ValueError("Development cache provenance mismatch")
        with np.load(path, allow_pickle=False) as values:
            vectors, colors = values["vectors"], values["colors"]
    ids = np.array([p["product_id"] for p in products])
    positions = {pid: row for row, pid in enumerate(ids)}
    labels = CatalogLabels(products, families)
    index = faiss.read_index(str(config.artifacts_dir / "products.index"))
    index.hnsw.efSearch = config.ef_search
    preparer = ShortlistRanking(reference, model, **next(settings()))
    records = []
    for case, vector, color in zip(cases, vectors, colors, strict=True):
        excluded = frozenset(positions[pid] for pid in labels.excluded_ids(case))
        slate = preparer.prepare(index, vector[None, :], color, 10, excluded)
        records.append((case["query_id"], slate, labels.relevant_ids(case)))
    return records, ids


def evaluate(sets, ranker=None):
    records, ids = sets
    ranks = []
    for _, slate, labels in records:
        offsets = slate.baseline[:10] if ranker is None else ranker.rank(slate, 10)[1]
        ranks.append((ids[offsets].tolist(), labels))
    return metrics(ranks), ranks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("dev", "test"))
    args = parser.parse_args()
    config = replace(SearchConfig.from_yaml(CONFIG_PATH), image_backend="onnx")
    fingerprint = provenance(config)
    if args.split == "test":
        selection = json.loads(SELECTION.read_text(encoding="utf-8"))
        if selection["sha256"] != fingerprint or not selection["selected"]:
            raise ValueError("New test requires locked development selection")
    values = components(config)
    _, _, reference, model = values
    if args.split == "dev":
        sets = {"v7": observe(config, V7, *values), "v8": observe(config, V8, *values)}
        baseline = {name: evaluate(data)[0] for name, data in sets.items()}
        results = []
        for policy in settings():
            probe = ShortlistRanking(reference, model, **policy)
            results.append({"settings": policy, "metrics": {name: evaluate(data, probe)[0]
                            for name, data in sets.items()}})
        eligible = [row for row in results if all(guards(row["metrics"][name], baseline[name]) for name in sets)]

        def gain(row):
            improvement = [(row["metrics"][name][key] - baseline[name][key]) / baseline[name][key]
                           for name in sets for key in ("mrr", "ndcg_at_10")]
            return min(improvement), sum(improvement)

        best = max(eligible, key=gain, default=None)
        SELECTION.write_text(json.dumps({"baseline": baseline, "selected": best, "trials": results,
            "passing": len(eligible), "sha256": fingerprint,
            "development_data": "Previously opened v7 and v8 test sets"}, indent=2), encoding="utf-8")
        print("DEV", baseline, "SELECTED", best, len(eligible), "/", len(results), flush=True)
        return
    data = observe(config, FOLDER, *values)
    policy = selection["selected"]["settings"]
    baseline, old = evaluate(data)
    chosen, new = evaluate(data, ShortlistRanking(reference, model, **policy))
    result = {"baseline": baseline, "selected": chosen, "settings": policy,
              "quality_gate_passed": guards(chosen, baseline),
              "targets_met": chosen["mrr"] >= .55 and chosen["ndcg_at_10"] >= .5,
              "paired_bootstrap_95pct": intervals(old, new),
              "selection_sha256": file_hash(SELECTION),
              "per_query": [{"query_id": row[0], "relevant_count": len(before[1]),
                             "baseline": before[0], "selected": after[0],
                             "baseline_hits": [pid in before[1] for pid in before[0]],
                             "selected_hits": [pid in before[1] for pid in after[0]]}
                            for row, before, after in zip(data[0], old, new, strict=True)]}
    REPORT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("V9 baseline", baseline, flush=True)
    print("V9 test", chosen, result["quality_gate_passed"], result["paired_bootstrap_95pct"], flush=True)


if __name__ == "__main__":
    main()
