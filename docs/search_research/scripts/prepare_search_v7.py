"""Freeze new validation and test families, excluding all previous query photos."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

from scripts.prepare_search_v3 import family_split
from scripts.prepare_search_v4 import CONFIG_PATH, write_atomic
from scripts.prepare_search_v6 import FOLDER as V6
from scripts.prepare_search_v6 import PRIOR_PATHS
from scripts.run_search_auto_v2 import sources
from src.search.clip_faiss import SearchConfig
from src.search.review_dataset import file_hash, read_cases

FOLDER = Path("data/search_eval/v7_image_20261126")
SPLITS = {"valid": 300, "test": 500}


def freeze(folder, splits, paths, version, *, partition_map=None):
    manifest = folder / "freeze.json"
    if manifest.is_file():
        print("Already frozen", folder)
        return
    config = SearchConfig.from_yaml(CONFIG_PATH)
    products, families = sources(config)
    previous = [q for path in paths for q in read_cases(path)]
    excluded = {q["source_product_code"] for q in previous if q.get("source_product_code")}
    old_photos = {q["image_filename"] for q in previous if q.get("image_filename")}
    seen = {file_hash(config.image_root / photo) for photo in old_photos}
    groups = {split: defaultdict(list) for split in splits}
    for product in products:
        family = families[product["product_id"]]
        partition = family_split(family)
        split = partition_map.get(partition) if partition_map is not None else partition
        if family not in excluded and split in groups:
            groups[split][family].append(product)
    seal = {"version": version, "splits": {}, "counts": splits,
            "source_sha256": {p.as_posix(): file_hash(p) for p in (CONFIG_PATH, config.products_csv,
                config.artifacts_dir / "products.jsonl", config.artifacts_dir / "products.index", *paths)}}
    if partition_map is not None:
        seal["family_partition_map"] = partition_map
    prefix = version.split("-", 1)[0]
    for split, target in splits.items():
        rng = random.Random(f"{prefix}-image-42:{split}")
        candidates = sorted(groups[split])
        rng.shuffle(candidates)
        cases, photo_hashes = [], {}
        for family in candidates:
            variants = list(groups[split][family])
            rng.shuffle(variants)
            for product in variants:
                pid = product["product_id"]
                photo = f"{pid[:3]}/{pid}.jpg"
                digest = file_hash(config.image_root / photo)
                if digest in seen:
                    continue
                seen.add(digest)
                photo_hashes[photo] = digest
                cases.append({"query_id": f"{prefix}-{split}-{len(cases)+1:03}", "intent_id": family,
                    "source_product_id": pid, "source_product_code": family, "split": split,
                    "mode": "image", "variant": "catalog_photo", "query_text": "", "image_filename": photo,
                    "exclude_source_family": True, "image_origin": "existing_catalog_photo",
                    "conditions": {"category": product["category_small"], "color": product["color"],
                                   "pattern": product["pattern"]}, "unscorable_requirements": []})
                break
            if len(cases) == target:
                break
        if len(cases) != target:
            raise ValueError(f"Only {len(cases)} independent photos in {split}")
        root = folder / split
        root.mkdir(parents=True, exist_ok=True)
        query_file, photo_file = root / "queries.jsonl", root / "photos.sha256.json"
        write_atomic(query_file, "".join(json.dumps(c, ensure_ascii=False)+"\n" for c in cases))
        write_atomic(photo_file, json.dumps(photo_hashes, indent=2, sort_keys=True))
        seal["splits"][split] = {"query_sha256": file_hash(query_file), "photos_manifest_sha256": file_hash(photo_file),
                                "families": target, "categories": len({q["conditions"]["category"] for q in cases})}
    write_atomic(manifest, json.dumps(seal, indent=2))
    print("Frozen", seal["splits"], flush=True)


def main():
    freeze(FOLDER, SPLITS, (*PRIOR_PATHS, V6 / "test/queries.jsonl"), "v7-image-catalog-20261126")


if __name__ == "__main__":
    main()
