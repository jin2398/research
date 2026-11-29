"""Freeze family-disjoint catalog photos for the final image-search evaluation."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

from scripts.prepare_search_v3 import family_split
from scripts.prepare_search_v4 import CONFIG_PATH, write_atomic
from scripts.run_search_auto_v2 import sources
from src.search.catalog import image_path_for
from src.search.clip_faiss import SearchConfig
from src.search.review_dataset import file_hash, read_cases

FOLDER = Path("data/search_eval/v5_image_20261126")
COUNTS = {"valid": 250, "test": 500}
SEED = 20261126
PRIOR_PATHS = tuple(
    FOLDER.parent / name / "queries.jsonl"
    for name in (
        "v2", "v2_auto", "v2_holdout_20261123", "v3_image_20261126",
        "v4_image_20261126/valid", "v4_image_20261126/test",
    )
)


def select_queries(config: SearchConfig, products: list[dict], families: dict[str, str]) -> dict:
    previous = [query for path in PRIOR_PATHS for query in read_cases(path)]
    excluded_families = {q["source_product_code"] for q in previous if q.get("source_product_code")}
    excluded_photos = {q["image_filename"] for q in previous if q.get("image_filename")}
    seen_photos = {file_hash(config.image_root / photo) for photo in excluded_photos}

    groups = {split: defaultdict(list) for split in COUNTS}
    for product in products:
        family = families[product["product_id"]]
        split = family_split(family)
        if split in groups and family not in excluded_families:
            groups[split][family].append(product)

    result = {}
    for split, count in COUNTS.items():
        rng = random.Random(f"image-v5:{SEED}:{split}")
        eligible = sorted(groups[split])
        rng.shuffle(eligible)
        cases, hashes = [], {}
        for family in eligible:
            variants = sorted(groups[split][family], key=lambda p: p["product_id"])
            rng.shuffle(variants)
            for product in variants:
                pid = product["product_id"]
                photo = image_path_for(config.image_root, f"{pid}.jpg")
                digest = file_hash(photo)
                if digest in seen_photos:
                    continue
                relative = photo.relative_to(config.image_root).as_posix()
                hashes[relative] = digest
                seen_photos.add(digest)
                cases.append({
                    "query_id": f"v5-{split}-{len(cases) + 1:03}",
                    "intent_id": family,
                    "split": split,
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
            if len(cases) == count:
                break
        if len(cases) != count:
            raise ValueError(f"Need {count} unique {split} photos, found {len(cases)}")
        result[split] = cases, hashes
    return result


def main() -> None:
    manifest_path = FOLDER / "freeze.json"
    if manifest_path.is_file():
        print("Already frozen", FOLDER)
        return
    config = SearchConfig.from_yaml(CONFIG_PATH)
    products, families = sources(config)
    selected = select_queries(config, products, families)

    source_paths = (
        CONFIG_PATH, config.products_csv, config.artifacts_dir / "products.jsonl",
        config.artifacts_dir / "products.index", *PRIOR_PATHS,
    )
    procedure_paths = tuple(map(Path, (
        "scripts/prepare_search_v5.py", "scripts/prepare_search_v4.py", "scripts/prepare_search_v3.py",
        "scripts/run_search_auto_v2.py", "src/search/review_dataset.py", "src/search/catalog.py",
    )))
    manifest = {
        "version": "v5-image-catalog-20261126",
        "seed": SEED,
        "counts": COUNTS,
        "catalog_rows": len(products),
        "source_sha256": {path.as_posix(): file_hash(path) for path in source_paths},
        "procedure_sha256": {path.as_posix(): file_hash(path) for path in procedure_paths},
        "splits": {},
        "protocol": [
            "Reuse the v3 family partition for separation from supervised training.",
            "Select one photo per family and exclude v2–v4 query families and exact image-byte duplicates.",
            "Exclude the source family from the retrieved candidates and from catalog relevance.",
            "Retain zero-relevance requests. Sample before looking at scores or relevance counts.",
            "Select on valid and open test only after recording a reproducible configuration.",
        ],
        "limitations": [
            "Catalog photos and attribute agreement are proxies for image-search relevance.",
            "These data do not measure suitability for user-taken photos or human style judgments.",
            "Product-family separation and query-photo byte checks do not detect visually near-duplicate photos.",
            "Family sampling does not balance all categories or image conditions.",
        ],
    }
    for split, (cases, hashes) in selected.items():
        folder = FOLDER / split
        folder.mkdir(parents=True, exist_ok=True)
        queries = folder / "queries.jsonl"
        photos = folder / "photos.sha256.json"
        write_atomic(queries, "".join(json.dumps(case, ensure_ascii=False) + "\n" for case in cases))
        write_atomic(photos, json.dumps(hashes, indent=2, sort_keys=True) + "\n")
        manifest["splits"][split] = {
            "query_sha256": file_hash(queries),
            "photos_manifest_sha256": file_hash(photos),
            "families": len(cases),
            "categories": len({case["conditions"]["category"] for case in cases}),
        }
    write_atomic(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"folder": FOLDER.as_posix(), "counts": COUNTS, "splits": manifest["splits"]}, indent=2))


if __name__ == "__main__":
    main()
