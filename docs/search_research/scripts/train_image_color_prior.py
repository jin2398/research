"""Train a small photo-color model on the established image training families."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from scripts.prepare_search_v3 import family_split
from scripts.run_search_auto_v2 import sources
from src.search.clip_faiss import SearchConfig
from src.search.image_color_prior import describe_color
from src.search.review_dataset import file_hash

ARTIFACT = Path("artifacts/search/image_color_prior_v4.npz")
IMAGES_PER_COLOR = 75


def main():
    config = SearchConfig.from_yaml(Path("config/search_full.yaml"))
    products, families = sources(config)
    rng = random.Random(42)
    shuffled = list(products)
    rng.shuffle(shuffled)
    by_color = defaultdict(list)
    family_colors = set()
    for row in shuffled:
        family = families[row["product_id"]]
        color = row["color"]
        if family_split(family) == "train" and (family, color) not in family_colors:
            by_color[color].append(row["product_id"])
            family_colors.add((family, color))
    colors = sorted({p["color"] for p in products})
    ids = [(i, pid) for i, color in enumerate(colors) for pid in by_color[color][:IMAGES_PER_COLOR]]

    def describe(pid):
        path = config.image_root / pid[:3] / (pid + ".jpg")
        with Image.open(path) as photo:
            return describe_color(photo)

    rows = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, descriptor in enumerate(pool.map(describe, (pid for _, pid in ids)), 1):
            rows.append(descriptor)
            if i % 500 == 0:
                print(f"Photo color descriptors {i}/{len(ids)}", flush=True)
    x = np.vstack(rows).astype("float64")
    labels = np.array([i for i, _ in ids], dtype="int64")
    y = np.eye(len(colors), dtype="float64")[labels]
    x_mean, y_mean = x.mean(axis=0), y.mean(axis=0)
    x -= x_mean
    regularization = 1.
    coefficients = np.linalg.solve(x.T @ x + regularization * np.eye(x.shape[1]), x.T @ (y - y_mean))
    bias = y_mean - x_mean @ coefficients
    np.savez_compressed(ARTIFACT, coefficients=coefficients.astype("float32"), bias=bias.astype("float32"))
    metadata = config.artifacts_dir / "products.jsonl"
    manifest = {"model_sha256": file_hash(ARTIFACT), "metadata_sha256": file_hash(metadata),
                "colors": colors, "train_photos": len(ids), "train_families": len({families[p] for _, p in ids}),
                "train_source_ids": [pid for _, pid in ids], "max_per_color": IMAGES_PER_COLOR,
                "algorithm": "ridge on foreground-weighted HSV histograms", "ridge_alpha": regularization,
                "sampling_seed": 42}
    ARTIFACT.with_suffix(".json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Trained image color prior from {len(ids)} photos", flush=True)


if __name__ == "__main__":
    main()
