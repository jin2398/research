"""Compare expanded shortlist policies on v8/v9 and a sealed 300-photo holdout."""

from __future__ import annotations

import argparse
import itertools
import json
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

import faiss
import numpy as np

from scripts.evaluate_image_patch_matching import PILOT, load_baseline, sampled_indices
from scripts.experiment_image_ranking_v4 import frozen_inputs, guards, hashes, query_vectors
from scripts.experiment_image_ranking_v5 import intervals
from scripts.experiment_image_ranking_v6 import metrics
from scripts.prepare_search_v8 import FOLDER as V8
from scripts.prepare_search_v9 import FOLDER as V9
from scripts.prepare_search_v10 import CONFIG_PATH, FOLDER as V10
from src.search.auto_evaluation import CatalogLabels
from src.search.clip_faiss import SearchConfig
from src.search.image_shortlist_ranking import ShortlistRanking, Slate
from src.search.review_dataset import file_hash, read_cases

FOLDER = Path("data/search_eval/image_candidate_rescue_20261127")
SELECTION = FOLDER / "selection.json"
RESULT = Path("docs/search_image_candidate_rescue_20261127.json")
PATCH_SUBSET = PILOT / "v10_subset/test/image_inputs.json"
V9_REPORT = Path("docs/search_image_shortlist_v9_20261127.json")
SELECTORS = (("depth", 40), ("depth", 120), ("affinity", 40), ("affinity", 120),
             ("groups", 4), ("groups", 12), ("combined", 80))


@dataclass
class Observation:
    query_id: str
    slate: Slate
    baseline: np.ndarray
    relevant: set[str]
    relevant_rows: set[int]
    selectors: dict
    group_sizes: np.ndarray
    legacy_rank: int | None
    group_rank: int | None


class EvidenceCapture:
    def __init__(self, evidence):
        self.evidence = evidence
        self.pool = None
        self.groups = None

    def prepare(self, *args):
        self.pool, self.groups = self.evidence.prepare(*args)
        return self.pool, self.groups


def inputs(config, folder):
    if folder == V10:
        protocol = json.loads((V10 / "freeze.json").read_text(encoding="utf-8"))
        seal = protocol["splits"]["test"]
        query_path = V10 / "test/queries.jsonl"
        manifest_path = V10 / "test/photos.sha256.json"
        for path, fingerprint in protocol["source_sha256"].items():
            if file_hash(Path(path)) != fingerprint:
                raise ValueError(f"Frozen source changed: {path}")
        if (file_hash(query_path) != seal["query_sha256"]
                or file_hash(manifest_path) != seal["photos_manifest_sha256"]):
            raise ValueError("The v10 holdout manifest has changed")
        cases = read_cases(query_path)
        patch_seal = json.loads(PATCH_SUBSET.read_text(encoding="utf-8"))["seal"]
        opened = set(sampled_indices(cases, 200).tolist())
        if len(cases) != 500 or patch_seal["parent"] != seal or opened != set(patch_seal["picked"]):
            raise ValueError("The prior 200-photo pilot does not match the holdout partition")
        reserved = [case for i, case in enumerate(cases) if i not in opened]
        expected = json.loads(manifest_path.read_text(encoding="utf-8"))
        paths = [config.image_root / case["image_filename"] for case in reserved]
        for path, case in zip(paths, reserved, strict=True):
            if file_hash(path) != expected[case["image_filename"]]:
                raise ValueError(f"Frozen photo changed: {case['query_id']}")
        (FOLDER / "test").mkdir(exist_ok=True)
        vectors, colors = query_vectors(config, "test", paths, {"parent": seal, "excluded": sorted(opened)},
                                       folder=FOLDER)
        return reserved, vectors, colors

    cases, _, seal = frozen_inputs(config, "test", folder=folder)
    path = folder / "test/image_inputs.npz"
    manifest = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    if manifest["seal"] != seal or manifest["cache_sha256"] != file_hash(path):
        raise ValueError("The development image cache failed verification")
    with np.load(path, allow_pickle=False) as data:
        return cases, data["vectors"], data["colors"]


def added_candidates(pool, slate, legacy_order, group_order, *, mode, budget, ranker):
    kept = np.isin(pool.rows, slate.rows)
    affinity = pool.cosine + (ranker.weight + ranker.coverage) * np.sqrt(slate.expected[pool.groups])
    affinity_order = np.argsort(-affinity, kind="stable")
    if mode == "depth":
        kept[legacy_order[~kept[legacy_order]][:budget]] = True
    elif mode == "affinity":
        kept[affinity_order[~kept[affinity_order]][:budget]] = True
    elif mode == "groups":
        for group in group_order[:ranker.extra_groups + budget]:
            kept[affinity_order[pool.groups[affinity_order] == group][:8]] = True
    elif mode == "combined":
        kept[affinity_order[~kept[affinity_order]][:budget // 2]] = True
        for group in group_order[:ranker.extra_groups + 8]:
            kept[affinity_order[pool.groups[affinity_order] == group][:4]] = True
    return kept


def observe(config, folder, products, families, reference, *, selectors=SELECTORS):
    cases, vectors, colors = inputs(config, folder)
    labels = CatalogLabels(products, families)
    ids = np.array([row["product_id"] for row in products])
    positions = {pid: i for i, pid in enumerate(ids)}
    index = faiss.read_index(str(config.artifacts_dir / "products.index"))
    index.hnsw.efSearch = config.ef_search
    joint = reference.reference
    original = joint.evidence
    group_sizes = np.bincount(original.group_for_row)
    capture = EvidenceCapture(original)
    joint.evidence = capture
    observations = []
    try:
        for case, vector, color in zip(cases, vectors, colors, strict=True):
            blocked = frozenset(positions[pid] for pid in labels.excluded_ids(case))
            slate = reference.prepare(index, vector[None, :], color, 10, blocked)
            pool = capture.pool
            scores, baseline = reference.rank(slate, 20)
            relevant = labels.relevant_ids(case)
            relevant_rows = {positions[pid] for pid in relevant}
            legacy = pool.cosine + joint.blend * joint.group_scores(pool)
            legacy -= joint.margin * ~np.isin(pool.rows, pool.baseline[:10])
            order = np.argsort(-legacy, kind="stable")
            group_order = np.argsort(-slate.expected, kind="stable")
            views = {}
            for mode, budget in selectors:
                kept = added_candidates(pool, slate, order, group_order, mode=mode, budget=budget, ranker=reference)
                views[(mode, budget)] = Slate(pool.rows[kept], pool.cosine[kept], pool.groups[kept],
                                              slate.expected, baseline, scores)
            expanded_match = np.isin(pool.rows, list(relevant_rows))
            if expanded_match.any():
                group_ids = np.unique(pool.groups[expanded_match])
                legacy_rank = int(np.flatnonzero(expanded_match[order])[0] + 1)
                group_rank = int(np.flatnonzero(np.isin(group_order, group_ids))[0] + 1)
            else:
                legacy_rank = group_rank = None
            observations.append(Observation(case["query_id"], slate, baseline, relevant, relevant_rows,
                                            views, group_sizes[capture.groups], legacy_rank, group_rank))
    finally:
        joint.evidence = original
    return observations, ids


def policy_grid(experiment):
    if experiment == "expected_gain":
        for (mode, budget), swaps, slack, weight, size_adjustment, allow_shortlisted in itertools.product(
                (("groups", 12), ("combined", 80)), (2, 4), (.06, .13), (.30, .65, 1.),
                (False, True), (False, True)):
            yield {"mode": mode, "budget": budget, "reserve": 1, "swaps": swaps, "slack": slack,
                   "weight": weight, "size_adjustment": size_adjustment, "expected_gain": True,
                   "allow_shortlisted": allow_shortlisted}
        return
    if experiment == "guarded":
        # Include a control that expands the candidate set without changing v9's
        # ranking formula. The swap rules can then be measured independently.
        for mode, budget in SELECTORS:
            yield {"mode": mode, "budget": budget, "reserve": 0, "bonus": 0., "concentration": .035}
        for (mode, budget), reserve, swaps, slack, weight in itertools.product(
                (("groups", 12), ("combined", 80)), (1, 3), (1, 2), (.035, .085, .16), (.25, .55)):
            yield {"mode": mode, "budget": budget, "reserve": reserve, "swaps": swaps,
                   "slack": slack, "weight": weight}
        return
    for (mode, budget), reserve, bonus, concentration in itertools.product(
            SELECTORS, (0, 1, 3), (0., .12, .24), (.025, .055)):
        yield {"mode": mode, "budget": budget, "reserve": reserve, "bonus": bonus,
               "concentration": concentration}


def swap_duplicates(row, selector, policy):
    """Spend duplicate slots on candidates with better group or visual evidence."""
    view = row.selectors[selector]
    ranked = row.baseline[:10].copy()
    positions = {row: i for i, row in enumerate(view.rows)}
    offsets = np.array([positions[row] for row in ranked])
    groups = view.groups[offsets]
    _, first = np.unique(groups, return_index=True)
    is_duplicate = ~np.isin(np.arange(len(ranked)), first)
    slots = np.flatnonzero(is_duplicate & (np.arange(len(ranked)) >= policy["reserve"]))
    gain = view.expected
    expected_gain = policy.get("expected_gain", False)
    if expected_gain:
        if policy["size_adjustment"]:
            discount = np.r_[0., np.cumsum(1 / np.log2(np.arange(2, 12)))]
            gain = gain / discount[row.group_sizes.clip(1, 10)]
        candidates = ~np.isin(view.rows, ranked)
    else:
        candidates = ~np.isin(view.groups, groups)
    if not policy.get("allow_shortlisted", False):
        candidates &= ~np.isin(view.rows, row.slate.rows)
    utility = view.cosine + policy["weight"] * np.sqrt(gain[view.groups])
    used = 0
    for slot in slots:
        eligible = candidates
        if expected_gain:
            eligible = (eligible & (gain[view.groups] > 1.05 * gain[groups[slot]])
                        & (view.cosine + policy["slack"] >= view.cosine[offsets[slot]]))
        eligible = np.flatnonzero(eligible)
        if not len(eligible):
            continue
        choice = eligible[utility[eligible].argmax()]
        if utility[choice] + policy["slack"] < utility[offsets[slot]]:
            continue
        ranked[slot] = view.rows[choice]
        if expected_gain:
            candidates[choice] = False
        else:
            candidates &= view.groups != view.groups[choice]
        used += 1
        if used == policy["swaps"]:
            break
    return ranked


def score(data, reference, policy=None):
    observations, ids = data
    guarded = policy is not None and "swaps" in policy
    if policy is not None:
        selector = policy["mode"], policy["budget"]
        if not guarded:
            ranker = ShortlistRanking(reference.reference, reference.model, weight=reference.weight,
                                      coverage=reference.coverage, reserve=policy["reserve"],
                                      concentration=policy["concentration"], extra_groups=reference.extra_groups)
    pairs = []
    for row in observations:
        if policy is None:
            ranked = row.baseline[:10]
        elif guarded:
            ranked = swap_duplicates(row, selector, policy)
        else:
            view = row.selectors[selector]
            adjusted = view.cosine + policy["bonus"] * np.sqrt(view.expected[view.groups])
            ranked = ranker.rank(view._replace(cosine=adjusted), 10)[1]
        pairs.append((ids[ranked].tolist(), row.relevant))
    return metrics(pairs), pairs


def audit(data):
    observations, _ = data
    missed = [row for row in observations if row.legacy_rank is not None
              and not (set(row.slate.rows) & row.relevant_rows)]
    diagnosis = Counter()
    for row in missed:
        diagnosis["legacy_top100"] += row.legacy_rank <= 100
        diagnosis["legacy_top140"] += row.legacy_rank <= 140
        diagnosis["legacy_top220"] += row.legacy_rank <= 220
        diagnosis["top4_groups"] += row.group_rank <= 4
        diagnosis["top8_groups"] += row.group_rank <= 8
        diagnosis["top16_groups"] += row.group_rank <= 16
    return {"misses": len(missed), "recovered_by": dict(diagnosis),
            "selector_recovered": {f"{mode}:{budget}": sum(bool(set(row.selectors[(mode, budget)].rows)
                                                                & row.relevant_rows) for row in missed)
                                    for mode, budget in SELECTORS},
            "missed_queries": [{"id": row.query_id, "first_legacy_rank": row.legacy_rank,
                                "best_group_rank": row.group_rank} for row in missed]}


def provenance(config):
    directory = config.artifacts_dir
    return hashes([Path(__file__), directory / "image_shortlist_ranking.json", directory / "products.index",
                   directory / "products.jsonl", Path("src/search/image_shortlist_ranking.py"),
                   Path("src/search/image_group_ranking.py"), PATCH_SUBSET,
                   *(folder / "freeze.json" for folder in (V8, V9, V10)),
                   *(folder / "test/image_inputs.json" for folder in (V8, V9))])


def select(runs, reference, fingerprint, experiment):
    baseline = {name: score(data, reference)[0] for name, data in runs.items()}
    v9_report = json.loads(V9_REPORT.read_text(encoding="utf-8"))
    reference_ids = runs["v9"][1]
    for observation, expected in zip(runs["v9"][0], v9_report["per_query"], strict=True):
        if (observation.query_id != expected["query_id"]
                or reference_ids[observation.baseline[:10]].tolist() != expected["selected"]):
            raise ValueError("Development evaluation did not reproduce the v9 ordering")
    trials = []
    for policy in policy_grid(experiment):
        values = {name: score(data, reference, policy)[0] for name, data in runs.items()}
        trials.append({"policy": policy, "metrics": values})
    eligible = [trial for trial in trials if all(guards(trial["metrics"][name], baseline[name]) for name in runs)]

    def gain(trial):
        ndcg_gain = [trial["metrics"][name]["ndcg_at_10"] - baseline[name]["ndcg_at_10"] for name in runs]
        mrr_gain = [trial["metrics"][name]["mrr"] - baseline[name]["mrr"] for name in runs]
        return min(ndcg_gain), sum(ndcg_gain), min(mrr_gain)

    selected = max(eligible, key=gain, default=None)
    report = {"baseline": baseline, "selected": selected, "passing": len(eligible), "trials": trials,
              "source_sha256": fingerprint, "candidate_audit": {name: audit(data) for name, data in runs.items()}}
    FOLDER.mkdir(parents=True, exist_ok=True)
    SELECTION.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("DEV", baseline, "PASSED", len(eligible), "/", len(trials), "SELECTED", selected, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("dev", "test"))
    parser.add_argument("--experiment", choices=("free", "guarded", "expected_gain"), default="free")
    args = parser.parse_args()
    config = replace(SearchConfig.from_yaml(CONFIG_PATH), image_backend="onnx")
    fingerprint = provenance(config)
    products, families, reference = load_baseline(config)
    if args.split == "dev":
        datasets = {name: observe(config, folder, products, families, reference)
                    for name, folder in (("v8", V8), ("v9", V9))}
        select(datasets, reference, fingerprint, args.experiment)
        return
    lock = json.loads(SELECTION.read_text(encoding="utf-8"))
    if not lock["selected"] or lock["source_sha256"] != fingerprint:
        raise ValueError("The 300-photo holdout needs a passing, unchanged development selection")
    policy = lock["selected"]["policy"]
    observations = observe(config, V10, products, families, reference,
                           selectors=((policy["mode"], policy["budget"]),))
    baseline, old = score(observations, reference)
    selected, new = score(observations, reference, policy)
    report = {"baseline": baseline, "selected": selected, "policy": policy,
              "quality_gate_passed": guards(selected, baseline),
              "targets_met": selected["mrr"] >= .55 and selected["ndcg_at_10"] >= .50,
              "paired_bootstrap_95pct": intervals(old, new), "selection_sha256": file_hash(SELECTION),
              "per_query": [{"query_id": row.query_id, "relevant_count": len(row.relevant),
                             "baseline": before[0], "selected": after[0],
                             "baseline_hits": [pid in row.relevant for pid in before[0]],
                             "selected_hits": [pid in row.relevant for pid in after[0]]}
                            for row, before, after in zip(observations[0], old, new, strict=True)]}
    RESULT.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("TEST", baseline, selected, "QUALITY GATE", report["quality_gate_passed"],
          "TARGETS MET", report["targets_met"], flush=True)


if __name__ == "__main__":
    main()
