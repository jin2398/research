"""Freeze new image queries independently of the previous development sets."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from pathlib import Path

from scripts.prepare_search_v3 import family_split
from scripts.run_search_auto_v2 import sources
from src.search.clip_faiss import SearchConfig
from src.search.review_dataset import file_hash, read_cases


FOLDER = Path("data/search_eval/v4_image_20261126")
CONFIG_PATH = Path("config/search_full.yaml")
COUNTS = {"valid": 200, "test": 400}
SEED = 20261126


def freeze_cases(products: list[dict], families: dict[str, str],
                 prior_paths: list[Path], image_root: Path) -> dict:
    # Exclude all prior query families (including hybrid probes) and repeated
    # photo bytes so the new sets cannot reuse known query images.
    prior = [case for path in prior_paths for case in read_cases(path)]
    prior_families = {case["source_product_code"] for case in prior if case.get("source_product_code")}
    prior_images = {case["image_filename"] for case in prior if case.get("image_filename")}
    seen_photos = {file_hash(image_root / name) for name in sorted(prior_images)}

    candidates: dict[str, dict[str, list[dict]]] = {split: defaultdict(list) for split in COUNTS}
    for product in products:
        family = families[product["product_id"]]
        split = family_split(family)
        if split in candidates and family not in prior_families:
            candidates[split][family].append(product)

    output = {}
    for split, count in COUNTS.items():
        rng = random.Random(f"{SEED}:{split}")
        eligible = sorted(candidates[split])
        rng.shuffle(eligible)
        cases, hashes = [], {}
        for family in eligible:
            variants = sorted(candidates[split][family], key=lambda product: product["product_id"])
            rng.shuffle(variants)
            for product in variants:
                pid = product["product_id"]
                name = f"{pid[:3]}/{pid}.jpg"
                photo_hash = file_hash(image_root / name)
                if photo_hash in seen_photos:
                    continue
                seen_photos.add(photo_hash)
                hashes[name] = photo_hash
                cases.append({
                    "query_id": f"v4-{split}-{len(cases) + 1:03}",
                    "intent_id": family,
                    "split": split,
                    "mode": "image",
                    "variant": "catalog_photo",
                    "query_text": "",
                    "source_product_id": pid,
                    "source_product_code": family,
                    "image_filename": name,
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
        output[split] = (cases, hashes)
    return output


def write_atomic(path: Path, content: str) -> None:
    pending = path.with_name(path.name + ".tmp")
    pending.write_text(content, encoding="utf-8")
    pending.replace(path)


def main() -> None:
    if (FOLDER / "freeze.json").exists():
        print("Already frozen", FOLDER)
        return
    config = SearchConfig.from_yaml(CONFIG_PATH)
    products, families = sources(config)
    prior_paths = sorted([
        *FOLDER.parent.glob("v2*/queries.jsonl"),
        FOLDER.parent / "v3_image_20261126/queries.jsonl",
    ])
    if not any(path.parent.name == "v2_holdout_20261123" for path in prior_paths):
        raise ValueError("The previous v2 holdout is required to exclude its query families")
    selected = freeze_cases(products, families, prior_paths, config.image_root)
    sources_to_hash = [
        CONFIG_PATH,
        config.products_csv,
        config.artifacts_dir / "products.jsonl",
        config.artifacts_dir / "products.index",
        *prior_paths,
    ]
    procedures = [
        Path("scripts/prepare_search_v4.py"),
        Path("scripts/prepare_search_v3.py"),
        Path("scripts/run_search_auto_v2.py"),
        Path("src/search/review_dataset.py"),
    ]
    manifest = {
        "version": "v4-image-catalog-20261126",
        "seed": SEED,
        "counts": COUNTS,
        "catalog_rows": len(products),
        "source_sha256": {p.as_posix(): file_hash(p) for p in sources_to_hash},
        "procedure_sha256": {p.as_posix(): file_hash(p) for p in procedures},
        "splits": {},
        "protocol": [
            "Use the existing v3 family_split to keep query families outside supervised training.",
            "Select one photo per family. Exclude all v2/v3 query families and duplicate query photo bytes.",
            "Ignore the source family in ranked results and relevance. Search the same full catalog.",
            "Keep zero-relevance requests at zero. Sample without seeing relevance counts or scores.",
            "Use valid for model and threshold selection. Open test only after recording the selected configuration.",
        ],
        "limitations": [
            "Catalog image queries measure exact agreement with category, color and graphical-appearance metadata.",
            "This test does not establish relevance for styled, cropped or user-taken photographs.",
            "Training separation is defined by product_code. Near-duplicate photos across families have not been audited.",
            "Random family sampling does not ensure balanced coverage across categories.",
        ],
    }
    for split, (cases, hashes) in selected.items():
        folder = FOLDER / split
        folder.mkdir(parents=True, exist_ok=True)
        queries, photos = folder / "queries.jsonl", folder / "photos.sha256.json"
        write_atomic(queries, "".join(json.dumps(case, ensure_ascii=False) + "\n" for case in cases))
        write_atomic(photos, json.dumps(hashes, indent=2, sort_keys=True) + "\n")
        manifest["splits"][split] = {
            "query_sha256": file_hash(queries),
            "photos_manifest_sha256": file_hash(photos),
            "families": len(cases),
            "categories": len({case["conditions"]["category"] for case in cases}),
        }
    write_atomic(FOLDER / "freeze.json", json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"folder": FOLDER.as_posix(), "counts": COUNTS, "splits": manifest["splits"]}, indent=2))


if __name__ == "__main__":
    main()
