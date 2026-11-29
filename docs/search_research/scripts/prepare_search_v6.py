"""Freeze the final test-only catalog photos independently of earlier splits."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

from scripts.prepare_search_v3 import family_split
from scripts.prepare_search_v4 import CONFIG_PATH, write_atomic
from scripts.prepare_search_v5 import FOLDER as V5_FOLDER
from scripts.prepare_search_v5 import PRIOR_PATHS as EARLIER_PATHS
from scripts.run_search_auto_v2 import sources
from src.search.catalog import image_path_for
from src.search.clip_faiss import SearchConfig
from src.search.review_dataset import file_hash, read_cases

FOLDER = Path("data/search_eval/v6_image_20261126")
COUNTS = {"test": 500}
SEED = 20261126
PRIOR_PATHS = (*EARLIER_PATHS, V5_FOLDER / "valid/queries.jsonl", V5_FOLDER / "test/queries.jsonl")


def main() -> None:
    manifest_path = FOLDER / "freeze.json"
    if manifest_path.is_file():
        print("Already frozen", FOLDER)
        return
    config = SearchConfig.from_yaml(CONFIG_PATH)
    products, families = sources(config)
    earlier = [query for path in PRIOR_PATHS for query in read_cases(path)]
    excluded_families = {q["source_product_code"] for q in earlier if q.get("source_product_code")}
    excluded_photos = {q["image_filename"] for q in earlier if q.get("image_filename")}
    seen_photos = {file_hash(config.image_root / photo) for photo in excluded_photos}
    eligible = defaultdict(list)
    for product in products:
        family = families[product["product_id"]]
        if family not in excluded_families and family_split(family) == "test":
            eligible[family].append(product)

    keys = sorted(eligible)
    rng = random.Random(f"image-v6:{SEED}:test")
    rng.shuffle(keys)
    cases, hashes = [], {}
    for family in keys:
        variants = sorted(eligible[family], key=lambda product: product["product_id"])
        rng.shuffle(variants)
        for product in variants:
            pid = product["product_id"]
            filename = image_path_for(config.image_root, f"{pid}.jpg")
            digest = file_hash(filename)
            if digest in seen_photos:
                continue
            relative = filename.relative_to(config.image_root).as_posix()
            hashes[relative] = digest
            seen_photos.add(digest)
            cases.append({
                "query_id": f"v6-test-{len(cases) + 1:03}",
                "intent_id": family,
                "split": "test",
                "mode": "image",
                "variant": "catalog_photo",
                "query_text": "",
                "source_product_id": pid,
                "source_product_code": family,
                "image_filename": relative,
                "exclude_source_family": True,
                "conditions": {
                    "category": product["category_small"],
                    "color": product["color"],
                    "pattern": product["pattern"],
                },
                "image_origin": "existing_catalog_photo",
                "unscorable_requirements": [],
            })
            break
        if len(cases) == COUNTS["test"]:
            break
    if len(cases) != COUNTS["test"]:
        raise ValueError(f"Need {COUNTS['test']} unique test photos, found {len(cases)}")

    source_paths = (
        CONFIG_PATH, config.products_csv, config.artifacts_dir / "products.jsonl",
        config.artifacts_dir / "products.index", *PRIOR_PATHS,
    )
    procedure_paths = tuple(map(Path, (
        "scripts/prepare_search_v6.py", "scripts/prepare_search_v5.py", "scripts/prepare_search_v4.py",
        "scripts/prepare_search_v3.py", "scripts/run_search_auto_v2.py",
        "src/search/review_dataset.py", "src/search/catalog.py",
    )))
    folder = FOLDER / "test"
    folder.mkdir(parents=True, exist_ok=True)
    queries, photos = folder / "queries.jsonl", folder / "photos.sha256.json"
    write_atomic(queries, "".join(json.dumps(case, ensure_ascii=False) + "\n" for case in cases))
    write_atomic(photos, json.dumps(hashes, indent=2, sort_keys=True) + "\n")
    manifest = {
        "version": "v6-image-catalog-20261126",
        "seed": SEED,
        "counts": COUNTS,
        "catalog_rows": len(products),
        "source_sha256": {path.as_posix(): file_hash(path) for path in source_paths},
        "procedure_sha256": {path.as_posix(): file_hash(path) for path in procedure_paths},
        "splits": {
            "test": {
                "query_sha256": file_hash(queries),
                "photos_manifest_sha256": file_hash(photos),
                "families": len(cases),
                "categories": len({case["conditions"]["category"] for case in cases}),
            },
        },
        "protocol": [
            "Use only the existing v3 test partition to keep query families outside supervised training.",
            "Select one photo per family and exclude existing v2–v5 query families and exact image-byte duplicates.",
            "Exclude the source family from the retrieved candidates and from catalog relevance.",
            "Retain zero-relevance requests. Sample before looking at scores or relevance counts.",
            "Evaluate this test only after locking the final configuration on earlier data.",
        ],
        "limitations": [
            "Catalog photos and attribute agreement are proxies for image-search relevance.",
            "These data do not measure suitability for user-taken photos or human style judgments.",
            "Product-family separation and query-photo byte checks do not detect visually near-duplicate photos.",
            "Family sampling does not balance all categories or image conditions.",
        ],
    }
    write_atomic(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"folder": FOLDER.as_posix(), "counts": COUNTS, "splits": manifest["splits"]}, indent=2))


if __name__ == "__main__":
    main()
