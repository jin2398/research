"""Lock candidate-protection settings on prior data, then score one final holdout."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

from scripts.experiment_image_ranking_v4 import frozen_inputs, guards, hashes, query_vectors
from scripts.experiment_image_ranking_v5 import (
    ARTIFACT, COLOR_ARTIFACT, evaluate, intervals, make_ranker, make_rows,
)
from scripts.prepare_search_v5 import CONFIG_PATH
from scripts.prepare_search_v6 import FOLDER
from scripts.run_search_auto_v2 import sources
from src.evaluation.search_metrics import evaluate_rankings
from src.search.auto_evaluation import CatalogLabels
from src.search.clip_faiss import SearchConfig
from src.search.image_balanced_ranking import ImageBalancedRanking, reserve_candidates
from src.search.image_color_ranking import ImageColorRanking
from src.search.review_dataset import file_hash

SELECTION = FOLDER / "selection.json"
REPORT = Path("docs/search_image_final_20261126.json")
BASE_SETTING = {"depth": 128, "search_width": 0, "blend": .015, "keep_first": False}


def make_balanced(config, products, policy):
    ranker = make_ranker(config, products, BASE_SETTING)
    return ImageBalancedRanking(ranker.evidence, ranker.means, ranker.deviations, ranker.coefficients,
                                **policy)


def seals():
    return hashes([Path(__file__), Path("src/search/image_balanced_ranking.py"),
                   Path("src/search/image_pair_ranking.py"), Path("src/search/image_color_ranking.py"),
                   ARTIFACT, ARTIFACT.with_suffix(".json"), COLOR_ARTIFACT, COLOR_ARTIFACT.with_suffix(".json"),
                   FOLDER / "freeze.json"])


def metrics(pairs):
    metric = asdict(evaluate_rankings(pairs))
    metric["hit_at_10"] = sum(bool(set(ranked) & relevant) for ranked, relevant in pairs) / len(pairs)
    return metric


def select(config, seal):
    datasets = {split: make_rows(config, split, [(128, 0)]) for split in ("valid", "test")}
    baseline = {split: evaluate(rows, None, ids)[0] for split, (rows, ids) in datasets.items()}
    combinations = []
    for reserved in (2, 3, 4, 5, 6, 7, 8, 10):
        for blend in (.008, .012, .015, .02, .03):
            scores = {}
            for split, (rows, catalog) in datasets.items():
                pairs = []
                for row in rows:
                    offsets, base, learned = row["pools"][128, 0]
                    order = reserve_candidates(base, base + blend * learned, 10, reserved)
                    pairs.append((catalog[offsets[order]].tolist(), row["relevant"]))
                scores[split] = metrics(pairs)
            combinations.append({"settings": {"reserved": reserved, "blend": blend}, "metrics": scores})
    passing = [trial for trial in combinations if all(guards(trial["metrics"][split], baseline[split])
                                                      for split in datasets)]

    def gain(trial):
        values = [(trial["metrics"][split][metric] - baseline[split][metric]) / baseline[split][metric]
                  for split in datasets for metric in ("mrr", "ndcg_at_10")]
        return min(values), sum(values)

    best = max(passing, key=gain) if passing else None
    record = {"baseline": baseline, "selected": best, "passing": len(passing), "trials": combinations,
              "development_data": "v5 valid and v5 test, both already opened before v6",
              "code_and_model_sha256": seal}
    SELECTION.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print("DEV selected", best, len(passing), "/", len(combinations), flush=True)


def test(config, seal):
    import faiss

    selection = json.loads(SELECTION.read_text(encoding="utf-8"))
    if selection["code_and_model_sha256"] != seal or not selection["selected"]:
        raise ValueError("Final holdout requires a locked development selection")
    setting = selection["selected"]["settings"]
    cases, paths, fingerprint = frozen_inputs(config, "test", folder=FOLDER)
    vectors, descriptors = query_vectors(config, "test", paths, fingerprint, folder=FOLDER)
    products, families = sources(config)
    ids = [p["product_id"] for p in products]
    positions = {pid: i for i, pid in enumerate(ids)}
    labels = CatalogLabels(products, families)
    ranker = make_balanced(config, products, setting)
    baseline_ranker = ImageColorRanking(ranker.evidence.color_prior, 128, .05)
    index = faiss.read_index(str(config.artifacts_dir / "products.index"))
    index.hnsw.efSearch = config.ef_search
    before, after, rows = [], [], []
    for case, vector, descriptor in zip(cases, vectors, descriptors, strict=True):
        relevant = labels.relevant_ids(case)
        blocked = frozenset(positions[pid] for pid in labels.excluded_ids(case))
        ordering = []
        for method in (baseline_ranker, ranker):
            _, ranked = method.search(index, vector[None, :], descriptor, 10, blocked)
            ordering.append([ids[row] for row in ranked[0]])
        old, new = ordering
        before.append((old, relevant))
        after.append((new, relevant))
        rows.append({"query_id": case["query_id"], "relevant_count": len(relevant),
                     "baseline": old, "selected": new, "baseline_hits": [pid in relevant for pid in old],
                     "selected_hits": [pid in relevant for pid in new]})
    baseline, selected = metrics(before), metrics(after)
    record = {"baseline": baseline, "selected": selected, "settings": setting,
              "quality_gate_passed": guards(selected, baseline),
              "paired_bootstrap_95pct": intervals(before, after),
              "selection_sha256": file_hash(SELECTION), "per_query": rows}
    REPORT.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print("V6 BASELINE", baseline, flush=True)
    print("V6 RESULT", selected, record["quality_gate_passed"], record["paired_bootstrap_95pct"], flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("split", choices=("dev", "test"))
    args = cli.parse_args()
    config = replace(SearchConfig.from_yaml(CONFIG_PATH), image_backend="onnx")
    action = select if args.split == "dev" else test
    action(config, seals())


if __name__ == "__main__":
    main()
