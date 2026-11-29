"""Run a small, fixed hard-pair pilot on the existing v9 candidate shortlist."""

from __future__ import annotations

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import faiss
import numpy as np
import torch
from PIL import Image

from scripts.experiment_image_ranking_v4 import frozen_inputs, hashes, query_vectors
from scripts.experiment_image_ranking_v9 import components
from scripts.prepare_search_v8 import FOLDER as V8
from scripts.prepare_search_v9 import FOLDER as V9
from scripts.prepare_search_v10 import CONFIG_PATH, FOLDER as V10
from scripts.train_image_patch_matching import ARTIFACT
from src.search.clip_faiss import SearchConfig
from src.search.image_patch_matching import image_patches, load_patch_encoder
from src.search.image_shortlist_ranking import ShortlistRanking
from src.search.review_dataset import file_hash

PILOT = Path("data/search_eval/image_patch_pilot_20261127")
SELECTION = PILOT / "selection.json"
REPORT = Path("docs/search_image_patch_match_20261127.json")
DEV_COUNT = 300
TEST_COUNT = 200
PAIR_DEPTH = 3
BLENDS = (.02, .04, .06, .09, .12, .18, .25)


def sampled_indices(cases, count):
    order = sorted(range(len(cases)), key=lambda i: hashlib.sha256(
        ("patch-pilot-42:" + cases[i]["query_id"]).encode()).hexdigest())
    return np.array(order[:count], dtype="int64")


def query_inputs(config, folder):
    cases, photos, seal = frozen_inputs(config, "test", folder=folder)
    picked = sampled_indices(cases, TEST_COUNT if folder == V10 else DEV_COUNT)
    selected = [cases[i] for i in picked]
    chosen_photos = [photos[i] for i in picked]
    if folder != V10:
        path = folder / "test/image_inputs.npz"
        marker = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
        if marker["seal"] != seal or marker["cache_sha256"] != file_hash(path):
            raise ValueError("The previous query embeddings do not match their manifest")
        with np.load(path, allow_pickle=False) as data:
            return selected, data["vectors"][picked], data["colors"][picked]
    # Keep the reserved v10 directory intact. Only this pre-sampled subset
    # is encoded and scored; the remaining requests are still unopened.
    subset = PILOT / "v10_subset"
    (subset / "test").mkdir(parents=True, exist_ok=True)
    subset_seal = {"parent": seal, "picked": picked.tolist(),
                   "selection_rule": "sha256(patch-pilot-42:query_id), first 200"}
    vectors, colors = query_vectors(config, "test", chosen_photos, subset_seal, folder=subset)
    return selected, vectors, colors


def family_diverse(rows, valid, products, families):
    """Take hard examples while avoiding repeated variants of one product."""
    included = []
    seen = set()
    for row in rows:
        if row not in valid:
            continue
        family = families[products[row]["product_id"]]
        if family not in seen:
            included.append(row)
            seen.add(family)
        if len(included) >= PAIR_DEPTH:
            break
    return included


def choose_pairs(config, folder, products, families, baseline):
    cases, vectors, colors = query_inputs(config, folder)
    ids = [p["product_id"] for p in products]
    positions = {pid: i for i, pid in enumerate(ids)}
    by_family = {}
    for row, pid in enumerate(ids):
        by_family.setdefault(families[pid], set()).add(row)
    index = faiss.read_index(str(config.artifacts_dir / "products.index"))
    index.hnsw.efSearch = config.ef_search
    examples = []
    for case, vector, descriptor in zip(cases, vectors, colors, strict=True):
        source = positions[case["source_product_id"]]
        blocked = frozenset(by_family[case["source_product_code"]])
        pool = baseline.prepare(index, vector[None, :], descriptor, 10, blocked)
        reference = pool.cosine + baseline.weight * np.sqrt(pool.expected[pool.groups])
        local = {row: j for j, row in enumerate(pool.rows)}
        preferred = pool.rows[np.argsort(-reference, kind="stable")]
        label = case["conditions"]
        comparable = [row for row in pool.rows if products[row]["category_small"] == label["category"]
                      and products[row]["color"] == label["color"]]
        positives = {row for row in comparable if products[row]["pattern"] == label["pattern"]}
        negatives = set(comparable) - positives
        good = family_diverse(preferred, positives, products, families)
        bad = family_diverse(preferred, negatives, products, families)
        pairs = [(positive, negative) for positive in good for negative in bad
                 if families[ids[positive]] != families[ids[negative]]]
        if pairs:
            margins = np.array([reference[local[a]]-reference[local[b]] for a,b in pairs])
            raw = np.array([pool.cosine[local[a]]-pool.cosine[local[b]] for a,b in pairs])
            examples.append((case["query_id"], source, pairs, margins, raw, label["pattern"]))
    return examples, len(cases)


def encode_items(config, products, model, chosen):
    def read(row):
        pid = products[row]["product_id"]
        with Image.open(config.image_root / pid[:3] / (pid + ".jpg")) as photo:
            return image_patches(photo)

    vectors = []
    with ThreadPoolExecutor(max_workers=4) as workers:
        photos = list(workers.map(read, chosen))
    with torch.inference_mode():
        for start in range(0, len(photos), 128):
            encoded, _ = model(torch.from_numpy(np.stack(photos[start:start+128])))
            vectors.extend(encoded.numpy())
    return dict(zip(chosen, vectors, strict=True))


def scores(config, folder, products, families, baseline, model):
    examples, sampled = choose_pairs(config, folder, products, families, baseline)
    if not examples:
        raise ValueError("No eligible cross-family hard pairs were found")
    items = {source for _, source, _, _, _, _ in examples}
    items.update(row for _, _, pairs, _, _, _ in examples for pair in pairs for row in pair)
    vectors = encode_items(config, products, model, sorted(items))
    records = []
    for key, source, pairs, base, clip, pattern in examples:
        query = vectors[source]
        patch = np.array([query @ (vectors[a] - vectors[b]) for a, b in pairs])
        records.append({"query_id": key, "reference": base, "clip": clip, "patch": patch, "pattern": pattern})
    return records, sampled


def load_baseline(config):
    products, families, reference, model = components(config)
    marker = config.artifacts_dir / "image_shortlist_ranking.json"
    saved = json.loads(marker.read_text(encoding="utf-8"))
    if saved["validated"] is not True:
        raise ValueError("The hard-pair pilot requires the verified v9 baseline")
    return products, families, ShortlistRanking(reference, model, **saved["settings"])


def pair_accuracy(margins):
    return np.mean((margins > 0) + .5 * (margins == 0))


def measure(records, blend):
    return float(np.mean([pair_accuracy(row["reference"] + blend*row["patch"]) for row in records]))


def evaluate(records, sampled, blend):
    baseline = measure(records, 0.)
    chosen = measure(records, blend)
    deltas = np.array([pair_accuracy(r["reference"] + blend*r["patch"]) - pair_accuracy(r["reference"])
                       for r in records])
    size = len(deltas)
    indices = np.random.default_rng(42).integers(size, size=(10000, size))
    ci = np.quantile(deltas[indices].mean(axis=1), [.025,.975]).tolist()
    return {"sampled_queries": sampled, "eligible_queries": size, "pairs": sum(len(r["reference"]) for r in records),
            "v9_score_before_diversity": baseline, "v9_plus_patch": chosen,
            "clip_only": float(np.mean([pair_accuracy(r["clip"]) for r in records])),
            "patch_only": float(np.mean([pair_accuracy(r["patch"]) for r in records])),
            "query_paired_ci95": ci}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("dev", "test"))
    args = parser.parse_args()
    config = replace(SearchConfig.from_yaml(CONFIG_PATH), image_backend="onnx")
    products, families, baseline = load_baseline(config)
    model, manifest = load_patch_encoder(ARTIFACT)
    if manifest["index_sha256"] != file_hash(config.artifacts_dir / "products.index"):
        raise ValueError("The patch classifier was trained with a different index")
    signature = hashes([Path(__file__), Path("src/search/image_patch_matching.py"),
                        ARTIFACT, ARTIFACT.with_suffix(".json"), V10/"freeze.json",
                        config.artifacts_dir / "image_shortlist_ranking.json"])
    PILOT.mkdir(parents=True, exist_ok=True)
    if args.split == "dev":
        controls = [scores(config, root, products, families, baseline, model) for root in (V8,V9)]
        ref = [measure(rows, 0) for rows, _ in controls]
        trials = [{"blend": blend, "accuracy": [measure(rows, blend) for rows, _ in controls]}
                  for blend in BLENDS]
        passing = [trial for trial in trials if all(v > old for v, old in zip(trial["accuracy"], ref))]
        best = max(passing, key=lambda t: min(v-o for v, o in zip(t["accuracy"], ref)), default=None)
        record = {"sha256": signature, "reference": ref,
                  "eligible_cases": [len(rows) for rows, _ in controls],
                  "selected": best, "trials": trials, "v10_scored": False}
        SELECTION.write_text(json.dumps(record, indent=2), encoding="utf-8")
        print("DEV", record, flush=True)
        return
    lock = json.loads(SELECTION.read_text(encoding="utf-8"))
    if lock["sha256"] != signature or not lock["selected"]:
        raise ValueError("The pilot test requires a locked improvement on both development sets")
    records, sampled = scores(config, V10, products, families, baseline, model)
    blend = lock["selected"]["blend"]
    summary = evaluate(records, sampled, blend)
    report = {"result": summary, "blend": blend, "selection_sha256": file_hash(SELECTION),
              "scope": "Within v9 candidates, cross-family pairs share query color/category. Positive matches graphical appearance. "
                       "Only the fixed subset of 200 catalog photos was eligible to be opened for this experiment.",
              "per_query": [{key: value.tolist() if isinstance(value, np.ndarray) else value
                             for key,value in row.items()} for row in records]}
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("PATCH PILOT", summary, "blend", blend, flush=True)


if __name__ == "__main__":
    main()
