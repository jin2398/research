"""Train a candidate pairwise scorer on separately held out training families."""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import faiss
import numpy as np
from PIL import Image

from scripts.prepare_search_v3 import family_split
from scripts.run_search_auto_v2 import sources
from scripts.train_image_color_prior import ARTIFACT as COLOR_ARTIFACT
from src.search.clip_faiss import SearchConfig
from src.search.image_attributes import FIELDS
from src.search.image_color_prior import ImageColorPrior, describe_color
from src.search.image_pair_ranking import CandidateEvidence
from src.search.review_dataset import file_hash

ARTIFACT = Path("artifacts/search/image_pair_ranking_v5.npz")
MAX_QUERY_FAMILIES = 2400


def head_training_family(family):
    return hashlib.sha256(("v5-rank:" + family).encode()).digest()[0] % 5 != 0


def fit_attribute_heads(vectors, products, train):
    classes = {field: sorted({p[field] for p in products}) for field in FIELDS}
    y = np.zeros((int(train.sum()), sum(map(len, classes.values()))), dtype="float64")
    row_ids = np.arange(len(y))
    offset = 0
    for field, values in classes.items():
        codes = {value: offset + i for i, value in enumerate(values)}
        y[row_ids, [codes[p[field]] for p, include in zip(products, train) if include]] = 1
        offset += len(values)
    x = vectors[train].astype("float64")
    xmean, ymean = x.mean(axis=0), y.mean(axis=0)
    x -= xmean
    weight = np.linalg.solve(x.T @ x + np.eye(x.shape[1]) * .1, x.T @ (y - ymean))
    return weight.astype("float32"), (ymean - xmean @ weight).astype("float32"), classes


def fit_preference_model(comparisons):
    differences = np.vstack(comparisons).astype("float64")
    deviations = differences.std(axis=0).clip(.015)
    x = differences / deviations
    weight = np.zeros(x.shape[1], dtype="float64")
    for _ in range(20):
        margin = np.clip(x @ weight, -30, 30)
        error = 1 / (1 + np.exp(margin))
        hessian = (x.T * (error * (1 - error))) @ x / len(x) + .025 * np.eye(len(weight))
        gradient = -(x.T @ error) / len(x) + .025 * weight
        step = np.linalg.solve(hessian, gradient)
        weight -= step
        if np.linalg.norm(step) < 1e-7:
            break
    return deviations.astype("float32"), weight.astype("float32")


def main():
    config = SearchConfig.from_yaml(Path("config/search_full.yaml"))
    products, families = sources(config)
    by_row = [families[p["product_id"]] for p in products]
    source_rows = np.array([family_split(family) == "train" for family in by_row])
    train = np.array([keep and head_training_family(family) for keep, family in zip(source_rows, by_row)])
    path = config.artifacts_dir / "products.index"
    index = faiss.read_index(str(path))
    index.hnsw.efSearch = 128
    vectors = index.reconstruct_n(0, len(products))
    weight, bias, classes = fit_attribute_heads(vectors, products, train)
    print("Attribute heads trained", int(train.sum()), flush=True)
    color_prior = ImageColorPrior.load(COLOR_ARTIFACT, products, config.artifacts_dir / "products.jsonl")
    color_manifest = json.loads(COLOR_ARTIFACT.with_suffix(".json").read_text(encoding="utf-8"))
    seen = {families[pid] for pid in color_manifest["train_source_ids"]}
    choices = defaultdict(list)
    for row, family in enumerate(by_row):
        if source_rows[row] and not train[row] and family not in seen:
            choices[family].append(row)
    generator = random.Random(42)
    chosen = generator.sample(sorted(choices), min(MAX_QUERY_FAMILIES, len(choices)))
    queries = [generator.choice(choices[family]) for family in chosen]
    evidence = CandidateEvidence(products, weight, bias, classes, color_prior)
    attributes = evidence.neighbors.codes[...]

    def describe(row):
        pid = products[row]["product_id"]
        with Image.open(config.image_root / pid[:3] / (pid + ".jpg")) as photo:
            return describe_color(photo)

    comparisons, centers = [], []
    numpy_rng = np.random.default_rng(42)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for j, (query_row, descriptor) in enumerate(zip(queries, pool.map(describe, queries)), 1):
            vector = vectors[query_row:query_row+1]
            distances, offsets = index.search(vector, 256)
            candidate = offsets[0]
            keep = np.array([row >= 0 and source_rows[row] and by_row[row] != by_row[query_row]
                             for row in candidate], dtype=bool)
            rows, cosine = candidate[keep], distances[0][keep]
            match = np.all(attributes[rows] == attributes[query_row], axis=1)
            positives, negatives = np.flatnonzero(match), np.flatnonzero(~match)
            if len(positives) and len(negatives):
                features = evidence.features(vector, descriptor, rows, cosine)
                good = positives[:12]
                hard = negatives[:20]
                extra = numpy_rng.choice(negatives, size=min(12, len(negatives)), replace=False)
                bad = np.unique(np.r_[hard, extra])
                comparisons.append((features[good, None] - features[bad]).reshape(-1, features.shape[1]))
                centers.append(features.mean(axis=0))
            if j % 500 == 0:
                print(f"Preference examples {j}/{len(queries)}; {len(comparisons)} with both labels", flush=True)
    if not comparisons:
        raise ValueError("No positive and negative candidate comparisons")
    means = np.mean(centers, axis=0)
    deviations, coefficients = fit_preference_model(comparisons)
    np.savez_compressed(ARTIFACT, head_weight=weight, head_bias=bias, means=means,
                        deviations=deviations, coefficients=coefficients)
    record = {"model_sha256": file_hash(ARTIFACT), "colors_sha256": file_hash(COLOR_ARTIFACT),
              "color_manifest_sha256": file_hash(COLOR_ARTIFACT.with_suffix(".json")),
              "index_sha256": file_hash(path), "metadata_sha256": file_hash(config.artifacts_dir / "products.jsonl"),
              "classes": classes, "train_head_products": int(train.sum()), "train_rank_families": len(queries),
              "head_families": len({family for family, keep in zip(by_row, train) if keep}),
              "train_rank_usable_families": len(comparisons),
              "pair_count": sum(len(row) for row in comparisons),
              "rank_family_ids": chosen, "source_split": "v3 train only; head/query families mutually disjoint"}
    ARTIFACT.with_suffix(".json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print("Trained candidate preference model", len(comparisons), record["pair_count"], flush=True)


if __name__ == "__main__":
    main()
