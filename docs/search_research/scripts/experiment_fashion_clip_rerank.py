"""Rescore v9 groups with FashionCLIP and retain every first v9 match."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from scripts.audit_image_ndcg_paths import SETS
from scripts.evaluate_image_patch_matching import load_baseline
from scripts.experiment_fashion_clip_pairs import EMBEDDINGS as PAIR_EMBEDDINGS
from scripts.experiment_fashion_clip_pairs import MODEL_DIR, MODEL_REVISION
from scripts.experiment_image_candidate_rescue import inputs
from scripts.experiment_image_missed_match_recovery import FOLDER as HOLDOUT
from scripts.experiment_image_ndcg_ranker import DISCOUNT, IDEAL, CandidateLists
from scripts.experiment_image_no_loss_ranking import first_match
from scripts.experiment_image_ranking_v4 import frozen_inputs, hashes, query_vectors
from scripts.experiment_image_ranking_v5 import intervals
from scripts.experiment_image_ranking_v6 import metrics
from scripts.prepare_search_v10 import CONFIG_PATH
from src.search.clip_faiss import SearchConfig, _feature_tensor
from src.search.image_attribute_retrieval import probability
from src.search.image_shortlist_ranking import group_inputs
from src.search.review_dataset import file_hash

FOLDER = Path("data/search_eval/image_fashion_clip_rerank_20261129")
CACHE = FOLDER / "fashion_image_vectors.npz"
SELECTION = FOLDER / "selection.json"
REPORT = Path("docs/search_image_fashion_clip_rerank_20261129.json")
PIN = "4977e3a54929eccf065ce449aeaf296f0e5cb6b28e8798c3c97d67cb2f6dafc9"
DEV_COUNT = 90


@dataclass
class Query:
    key: str
    source: int
    candidates: np.ndarray
    groups: np.ndarray
    representatives: np.ndarray
    head: np.ndarray
    prior: np.ndarray
    confidence: np.ndarray
    relevant: set[str]


def collect(config, builder, folder, *, sample):
    cases, vectors, colors = inputs(config, folder)
    chosen = sorted(range(len(cases)), key=lambda i: hashlib.sha256(
        ("fashion-rerank-994:" + cases[i]["query_id"]).encode()).digest()) if sample else range(len(cases))
    rows = []
    ranker = builder.ranker
    joint = ranker.reference
    for i in chosen[:DEV_COUNT] if sample else chosen:
        case = cases[i]
        relevant = builder.catalog.relevant_ids(case)
        blocked = frozenset(builder.positions[pid] for pid in builder.catalog.excluded_ids(case))
        original = builder.make(case["query_id"], vectors[i], colors[i], blocked, relevant)
        pool = builder.capture.pool
        grouped = group_inputs(pool)
        expected = .75 * ranker.model.posterior(grouped) + .25 * probability(
            (pool.features / joint.scales) @ joint.coefficients / 1.5)
        _, representative_index = np.unique(pool.groups[np.argsort(-pool.cosine, kind="stable")], return_index=True)
        order = np.argsort(-pool.cosine, kind="stable")
        representative = order[representative_index]
        before = original.rows[original.head]
        offsets = {row: at for at, row in enumerate(pool.rows)}
        reserved = pool.groups[[offsets[row] for row in before]]
        likely = np.argsort(-expected, kind="stable")[:8]
        visual = np.argsort(-pool.cosine[representative], kind="stable")[:5]
        active_groups = np.unique(np.r_[reserved, likely, visual])
        selected_rows = np.isin(pool.groups, active_groups)
        local_group = np.searchsorted(active_groups, pool.groups[selected_rows])
        rows_in_pool = pool.rows[selected_rows]
        local_positions = {row: at for at, row in enumerate(rows_in_pool)}
        head = np.array([local_positions[row] for row in before])
        prior = pool.cosine[selected_rows] + ranker.weight * np.sqrt(expected[pool.groups[selected_rows]])
        rows.append(Query(case["query_id"], builder.positions[case["source_product_id"]], rows_in_pool, local_group,
                          pool.rows[representative[active_groups]], head, prior, expected[active_groups], relevant))
    return rows


def cached_vectors(fingerprint, builder):
    data = {}
    metadata_path = PAIR_EMBEDDINGS.with_suffix(".json")
    if metadata_path.is_file() and PAIR_EMBEDDINGS.is_file():
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if (metadata["weights_sha256"] == fingerprint["weights"] and metadata["vectors_sha256"] == file_hash(PAIR_EMBEDDINGS)):
            with np.load(PAIR_EMBEDDINGS, allow_pickle=False) as initial:
                data.update({builder.positions[pid]: vector for pid, vector in zip(initial["ids"], initial["vectors"], strict=True)})
    if CACHE.is_file():
        with np.load(CACHE, allow_pickle=False) as cache:
            if json.loads(str(cache["fingerprint"])) != fingerprint:
                raise ValueError("Cached FashionCLIP vectors belong to different model or catalog files")
            data.update(zip(cache["positions"], cache["vectors"], strict=True))
    return data


def ensure_vectors(config, builder, rows):
    from transformers import CLIPImageProcessor, CLIPModel

    fingerprint = {"revision": MODEL_REVISION, "weights": file_hash(MODEL_DIR / "model.safetensors"),
                   "processor": file_hash(MODEL_DIR / "preprocessor_config.json"),
                   "catalog": file_hash(config.artifacts_dir / "products.jsonl")}
    if fingerprint["weights"] != PIN:
        raise ValueError("The expected FashionCLIP checkpoint changed")
    data = cached_vectors(fingerprint, builder)
    required = {int(pid) for row in rows for pid in np.r_[row.source, row.representatives]}
    missing = sorted(required - data.keys())
    print("FashionCLIP photos", len(required), "cached", len(required)-len(missing), "to encode", len(missing), flush=True)
    if not missing:
        return data
    processor = CLIPImageProcessor.from_pretrained(MODEL_DIR, local_files_only=True)
    model = CLIPModel.from_pretrained(MODEL_DIR, use_safetensors=True, local_files_only=True).eval()

    def read(position):
        pid = builder.ids[position]
        with Image.open(config.image_root / pid[:3] / f"{pid}.jpg") as photo:
            return photo.convert("RGB")

    def save():
        tmp = CACHE.with_suffix(".tmp")
        with tmp.open("wb") as handle:
            # Stored as an atomic checkpoint. Retain FP32 cosine comparisons.
            np.savez(handle, positions=np.array(list(data)), vectors=np.stack(list(data.values())),
                     fingerprint=json.dumps(fingerprint))
        os.replace(tmp, CACHE)

    FOLDER.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as workers, torch.inference_mode():
        for start in range(0, len(missing), 12):
            chunk = missing[start:start+12]
            photos = list(workers.map(read, chunk))
            try:
                pixels = processor(images=photos, return_tensors="pt")["pixel_values"]
                result = torch.nn.functional.normalize(_feature_tensor(model.get_image_features(pixel_values=pixels)).float(), dim=1)
                if not torch.isfinite(result).all() or (result.norm(dim=1) < .99).any():
                    raise ValueError("FashionCLIP returned invalid image vectors")
                data.update(zip(chunk, result.numpy(), strict=True))
            finally:
                for photo in photos:
                    photo.close()
            if (start + 12) % 240 == 0 or start+12 >= len(missing):
                save()
                print("Encoded", min(start+12, len(missing)), "/", len(missing), flush=True)
    return data


def rank(row, score, *, limit, margin, cap):
    result = row.head.copy()
    _, first = np.unique(row.groups[row.head], return_index=True)
    duplicate = np.setdiff1d(np.arange(len(result)), first)
    available = ~np.isin(np.arange(len(score)), result)
    counts = np.bincount(row.groups[result], minlength=len(row.confidence))
    for _ in range(limit):
        best = None
        allowed = available & (counts[row.groups] < cap)
        for slot in duplicate:
            current = row.head[slot]
            options = np.flatnonzero(allowed & (row.groups != row.groups[current]) & (score > score[current] + margin))
            if not len(options):
                continue
            index = options[score[options].argmax()]
            delta = DISCOUNT[slot] * (score[index] - score[current])
            if best is None or delta > best[0]:
                best = (delta, slot, index)
        if best is None:
            break
        _, slot, index = best
        result[slot] = index
        duplicate = duplicate[duplicate != slot]
        available[index] = False
        counts[row.groups[index]] += 1
        counts[row.groups[row.head[slot]]] -= 1
    return result


def evaluate(rows, photo_scores, ids, policy=None):
    pairs, changed, rescued, earlier = [], 0, 0, 0
    for row, fashion in zip(rows, photo_scores, strict=True):
        if policy is None:
            result = row.head
        else:
            scores = row.prior + policy["weight"] * fashion[row.groups]
            result = rank(row, scores, limit=policy["limit"], margin=policy["margin"], cap=policy["cap"])
        old, new = ids[row.candidates[row.head]].tolist(), ids[row.candidates[result]].tolist()
        before, after = first_match(old, row.relevant), first_match(new, row.relevant)
        if after > before:
            raise ValueError(f"First relevant position regressed for {row.key}")
        changed += old != new
        rescued += before == 11 and after < 11
        earlier += after < before
        pairs.append((new, row.relevant))
    return {"metrics": metrics(pairs), "changed": changed, "new_hits": rescued,
            "earlier_first_match": earlier}, pairs


def bound(rows, ids):
    values = []
    for row in rows:
        if not row.relevant:
            values.append(0.)
            continue
        _, anchors = np.unique(row.groups[row.head], return_index=True)
        head_ids = ids[row.candidates[row.head]]
        preserved_hits = [slot for slot in anchors if head_ids[slot] in row.relevant]
        remaining = sum(pid in row.relevant for pid in ids[row.candidates]) - len(preserved_hits)
        duplicates = np.setdiff1d(np.arange(len(row.head)), anchors)
        values.append((DISCOUNT[preserved_hits].sum() + DISCOUNT[duplicates[:remaining]].sum()) / IDEAL[min(10, len(row.relevant))])
    return float(np.mean(values))


def fashion_scores(rows, data):
    return [np.stack([data[pid] for pid in row.representatives]) @ data[row.source] for row in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("dev", "test"))
    args = parser.parse_args()
    config = replace(SearchConfig.from_yaml(CONFIG_PATH), image_backend="onnx")
    builder = CandidateLists(config, load_baseline(config))
    signature = hashes([Path(__file__), HOLDOUT / "freeze.json", MODEL_DIR / "preprocessor_config.json",
                        config.artifacts_dir / "image_shortlist_ranking.json", config.artifacts_dir / "products.index"])
    if args.stage == "test":
        locked = json.loads(SELECTION.read_text(encoding="utf-8"))
        if locked["source_sha256"] != signature or not locked["selected"]:
            raise ValueError("Independent evaluation requires a locked development improvement")
        _, photos, seal = frozen_inputs(config, "test", folder=HOLDOUT)
        query_vectors(config, "test", photos, seal, folder=HOLDOUT)
        rows = collect(config, builder, HOLDOUT, sample=False)
        scores = fashion_scores(rows, ensure_vectors(config, builder, rows))
        before, old = evaluate(rows, scores, builder.ids)
        after, new = evaluate(rows, scores, builder.ids, locked["selected"]["policy"])
        value = {"v9": before, "fashion_rerank": after, "policy": locked["selected"]["policy"],
                 "oracle": bound(rows, builder.ids), "paired_95pct": intervals(old, new),
                 "selection_sha256": file_hash(SELECTION), "targets_met": after["metrics"]["mrr"] >= .55
                 and after["metrics"]["ndcg_at_10"] >= .50}
        REPORT.write_text(json.dumps(value, indent=2), encoding="utf-8")
        print("TEST", value, flush=True)
        return

    datasets = {name: collect(config, builder, root, sample=True) for name, root in SETS if name != "earlier300"}
    data = ensure_vectors(config, builder, [row for rows in datasets.values() for row in rows])
    scores = {name: fashion_scores(rows, data) for name, rows in datasets.items()}
    references = {name: evaluate(rows, scores[name], builder.ids)[0] for name, rows in datasets.items()}
    trials = []
    for weight, limit, margin, cap in itertools.product((0., .5, 1., 2., 4.), (2, 4, 10), (.01, .035, .075), (4, 10)):
        policy = dict(weight=weight, limit=limit, margin=margin, cap=cap)
        values = {name: evaluate(rows, scores[name], builder.ids, policy)[0] for name, rows in datasets.items()}
        trials.append({"policy": policy, "scores": values})

    def gain(trial):
        return min(trial["scores"][name]["metrics"]["ndcg_at_10"] - result["metrics"]["ndcg_at_10"]
                   for name, result in references.items())

    eligible = [trial for trial in trials if trial["policy"]["weight"] and gain(trial) > 0]
    selected = max(eligible, key=gain, default=None)
    value = {"scope": "Deterministic samples of previously scored images", "v9": references,
             "oracle": {name: bound(rows, builder.ids) for name, rows in datasets.items()},
             "passing": len(eligible), "selected": selected, "trials": trials,
             "query_ids": {name: [row.key for row in rows] for name, rows in datasets.items()}, "source_sha256": signature}
    SELECTION.write_text(json.dumps(value, indent=2), encoding="utf-8")
    print("Development", {key: data for key, data in value.items() if key not in ("trials", "query_ids", "source_sha256")}, flush=True)


if __name__ == "__main__":
    main()
