"""Choose a final candidate ranker on v5 validation, then open the frozen test."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import faiss
import numpy as np

from scripts.experiment_image_ranking_v4 import frozen_inputs, guards, hashes, query_vectors
from scripts.prepare_search_v5 import CONFIG_PATH, FOLDER
from scripts.run_search_auto_v2 import sources
from scripts.train_image_color_prior import ARTIFACT as COLOR_ARTIFACT
from scripts.train_image_pair_ranking import ARTIFACT
from src.evaluation.search_metrics import evaluate_rankings, ndcg_at_k, reciprocal_rank
from src.search.auto_evaluation import CatalogLabels
from src.search.clip_faiss import SearchConfig
from src.search.image_color_prior import ImageColorPrior
from src.search.image_color_ranking import ImageColorRanking
from src.search.image_pair_ranking import CandidateEvidence, ImagePairRanking
from src.search.review_dataset import file_hash

SELECTION = FOLDER / "selection.json"
REPORT = Path("docs/search_image_v5_experiment_20261126.json")
POOLS = ((128, 0), (192, 192), (256, 256), (384, 384))
BLENDS = (0., .008, .015, .025, .04, .06, .085, .12)


def make_ranker(config, products, settings):
    model = json.loads(ARTIFACT.with_suffix(".json").read_text(encoding="utf-8"))
    index_path = config.artifacts_dir / "products.index"
    metadata_path = config.artifacts_dir / "products.jsonl"
    if (model["model_sha256"] != file_hash(ARTIFACT) or model["index_sha256"] != file_hash(index_path)
            or model["metadata_sha256"] != file_hash(metadata_path)
            or model["colors_sha256"] != file_hash(COLOR_ARTIFACT)
            or model["color_manifest_sha256"] != file_hash(COLOR_ARTIFACT.with_suffix(".json"))):
        raise ValueError("Candidate model is not verified for these artifacts")
    color = ImageColorPrior.load(COLOR_ARTIFACT, products, metadata_path)
    with np.load(ARTIFACT, allow_pickle=False) as saved:
        evidence = CandidateEvidence(products, saved["head_weight"], saved["head_bias"], model["classes"], color)
        return ImagePairRanking(evidence, saved["means"], saved["deviations"], saved["coefficients"], **settings)


def trials():
    for depth, width in POOLS:
        for blend in BLENDS:
            for protected in (False, True):
                yield {"depth": depth, "search_width": width, "blend": blend, "keep_first": protected}


def make_rows(config, split, needed):
    cases, paths, seal = frozen_inputs(config, split, folder=FOLDER)
    vectors, descriptors = query_vectors(config, split, paths, seal, folder=FOLDER)
    products, families = sources(config)
    ranker = make_ranker(config, products, next(trials()))
    v4 = ImageColorRanking(ranker.evidence.color_prior, 128, .05)
    index = faiss.read_index(str(config.artifacts_dir / "products.index"))
    index.hnsw.efSearch = config.ef_search
    labels = CatalogLabels(products, families)
    catalog_ids = np.array([p["product_id"] for p in products])
    positions_by_id = {pid: i for i, pid in enumerate(catalog_ids)}
    rows = []
    for case, vector, descriptor in zip(cases, vectors, descriptors):
        relevant = labels.relevant_ids(case)
        blocked = frozenset(positions_by_id[pid] for pid in labels.excluded_ids(case))
        vector = vector[None, :]
        _, reference = v4.search(index, vector, descriptor, 10, blocked)
        record = {"id": case["query_id"], "relevant": relevant, "baseline": reference[0], "pools": {}}
        for depth, width in needed:
            ranker.depth, ranker.search_width = depth, width
            offsets, cosine = ranker.pool(index, vector, 10, blocked)
            learned = ranker.adjustment(ranker.evidence.features(vector, descriptor, offsets, cosine))
            color_score = ranker.evidence.color_prior.candidate_scores(descriptor, offsets)
            record["pools"][depth, width] = offsets, cosine + .05 * color_score, learned
        rows.append(record)
    return rows, catalog_ids


def rank(record, options, catalog_ids):
    if options is None:
        return catalog_ids[record["baseline"]].tolist()
    rows, cosine, learned = record["pools"][options["depth"], options["search_width"]]
    order = np.argsort(-(cosine + options["blend"] * learned), kind="stable")
    if options["keep_first"] and len(record["baseline"]):
        first = np.flatnonzero(rows == record["baseline"][0])
        if len(first):
            order = np.r_[first, order[order != first[0]]]
    return catalog_ids[rows[order[:10]]].tolist()


def evaluate(rows, options, catalog_ids):
    pairs = [(rank(row, options, catalog_ids), row["relevant"]) for row in rows]
    result = asdict(evaluate_rankings(pairs))
    result["hit_at_10"] = sum(bool(set(ids) & relevant) for ids, relevant in pairs) / len(pairs)
    return result, pairs


def intervals(before, after):
    deltas = np.array([
        (reciprocal_rank(new, relevant) - reciprocal_rank(old, relevant),
         ndcg_at_k(new, relevant) - ndcg_at_k(old, relevant))
        for (old, relevant), (new, _) in zip(before, after)
    ])
    n = len(deltas)
    indices = np.random.default_rng(42).integers(n, size=(10000, n))
    quantiles = np.quantile(deltas[indices].mean(axis=1), [.025, .975], axis=0)
    return {name: quantiles[:, i].tolist() for i, name in enumerate(("mrr", "ndcg_at_10"))}


def input_seal():
    return hashes([Path(__file__), Path("src/search/image_pair_ranking.py"), ARTIFACT,
                   ARTIFACT.with_suffix(".json"), COLOR_ARTIFACT, COLOR_ARTIFACT.with_suffix(".json"),
                   FOLDER / "freeze.json", Path("src/search/image_color_ranking.py")])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("split", choices=("valid", "test"))
    args = ap.parse_args()
    config = replace(SearchConfig.from_yaml(CONFIG_PATH), image_backend="onnx")
    seal = input_seal()
    if args.split == "test":
        saved = json.loads(SELECTION.read_text(encoding="utf-8"))
        if saved["code_and_model_sha256"] != seal or saved["selected"] is None:
            raise ValueError("Frozen test requires the original validation selection")
        selected = saved["selected"]["settings"]
        needed = [(selected["depth"], selected["search_width"])]
    else:
        needed = POOLS
    rows, ids = make_rows(config, args.split, needed)
    baseline, before = evaluate(rows, None, ids)
    print("V4 baseline", baseline, flush=True)
    if args.split == "valid":
        results = [{"settings": settings, "metrics": evaluate(rows, settings, ids)[0]} for settings in trials()]
        passing = [trial for trial in results if guards(trial["metrics"], baseline)]

        def gain(trial):
            result = trial["metrics"]
            gains = [(result[k] - baseline[k]) / baseline[k] for k in ("mrr", "ndcg_at_10")]
            return min(gains), sum(gains)

        best = max(passing, key=gain) if passing else None
        record = {"baseline": baseline, "selected": best, "passing": len(passing), "trials": results,
                  "code_and_model_sha256": seal}
        SELECTION.write_text(json.dumps(record, indent=2), encoding="utf-8")
        print("VALID selected", best, len(passing), "/", len(results), flush=True)
        return
    improved, after = evaluate(rows, selected, ids)
    key = selected["depth"], selected["search_width"]
    record = {"baseline": baseline, "selected": improved, "settings": selected,
              "quality_gate_passed": guards(improved, baseline),
              "paired_bootstrap_95pct": intervals(before, after),
              "selection_sha256": file_hash(SELECTION),
              "candidate_hit_count": sum(bool(set(ids[row["pools"][key][0]]) & row["relevant"]) for row in rows),
              "per_query": [{"query_id": row["id"], "relevant_count": len(old[1]), "baseline": old[0],
                             "selected": new[0], "baseline_hits": [pid in old[1] for pid in old[0]],
                             "selected_hits": [pid in old[1] for pid in new[0]]}
                            for row, old, new in zip(rows, before, after)]}
    REPORT.write_text(json.dumps(record, indent=2), encoding="utf-8")
    print("TEST", improved, record["quality_gate_passed"], record["paired_bootstrap_95pct"], flush=True)


if __name__ == "__main__":
    main()
