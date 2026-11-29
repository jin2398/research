"""Learn exact-attribute group preferences on v7 calibration families."""

from __future__ import annotations

import hashlib
import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import faiss
import numpy as np
from PIL import Image

from scripts.experiment_image_ranking_v7 import setup
from scripts.prepare_search_v3 import family_split
from scripts.train_image_pair_ranking import fit_preference_model
from src.search.clip_faiss import SearchConfig
from src.search.image_color_prior import describe_color
from src.search.image_group_ranking import GroupEvidence
from src.search.review_dataset import file_hash

ARTIFACT = Path("artifacts/search/image_group_ranking_v8.npz")


def main():
    config = SearchConfig.from_yaml(Path("config/search_full.yaml"))
    products, families, catalog = setup(config)
    marker = config.artifacts_dir / "image_expanded_ranking.json"
    reference = json.loads(marker.read_text())["settings"]
    evidence = GroupEvidence(catalog, reference)
    index = faiss.read_index(str(config.artifacts_dir / "products.index"))
    index.hnsw.efSearch = config.ef_search
    family_rows, selected = {}, {}
    order = list(range(len(products)))
    random.Random(42).shuffle(order)
    for row in order:
        family = families[products[row]["product_id"]]
        family_rows.setdefault(family, set()).add(row)
        if (family_split(family) == "train"
                and hashlib.sha256(("v7-classifier:" + family).encode()).digest()[0] % 10 == 0):
            selected.setdefault(family, row)
    samples = list(selected.items())[:2400]

    def describe(pair):
        _, row = pair
        pid = products[row]["product_id"]
        with Image.open(config.image_root / pid[:3] / (pid + ".jpg")) as photo:
            return describe_color(photo)

    comparisons = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, ((family, row), descriptor) in enumerate(zip(samples, pool.map(describe, samples)), 1):
            vector = index.reconstruct(row)[None, :]
            observation, groups = evidence.prepare(index, vector, descriptor, 10, frozenset(family_rows[family]))
            positive = groups == evidence.group_for_row[row]
            if np.any(positive) and np.any(~positive):
                comparisons.append(observation.features[positive] - observation.features[~positive])
            if i % 500 == 0:
                print("Joint calibration", i, "/", len(samples), "usable", len(comparisons), flush=True)
    scales, coefficients = fit_preference_model(comparisons)
    np.savez_compressed(ARTIFACT, scales=scales, coefficients=coefficients)
    record = {"model_sha256": file_hash(ARTIFACT), "baseline_sha256": file_hash(marker),
              "train_groups": len(samples), "usable_groups": len(comparisons),
              "pair_count": sum(map(len, comparisons)),
              "partition": "One query per v7 attribute-classifier calibration family, v3 train only"}
    ARTIFACT.with_suffix(".json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(record, flush=True)


if __name__ == "__main__":
    main()
