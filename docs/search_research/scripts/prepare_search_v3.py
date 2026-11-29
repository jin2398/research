"""Freeze family-disjoint image probes and audit labels before experiments."""
from __future__ import annotations

import csv
import hashlib
import json
import random
import shutil
from collections import Counter
from pathlib import Path

from src.search.review_dataset import file_hash

FOLDER = Path("data/search_eval/v3_image_20261126")
FIELDS = ("category_small", "color", "pattern")


def family_split(family: str) -> str:
    bucket = int(hashlib.sha256(("image-v3-seed42:" + family).encode()).hexdigest()[:8], 16) % 10
    return "train" if bucket < 8 else "valid" if bucket == 8 else "test"


def main():
    folder = FOLDER
    if (folder / "freeze.json").exists():
        print("Already frozen:", folder)
        return
    root = Path(".")
    snapshot = root / "dist/search_before_improvement_20261126"
    files = [*Path("src/search").glob("*.py"), Path("src/serving/api.py"),
             Path("src/serving/search_bridge.py"), Path("config/search_full.yaml")]
    for path in files:
        destination = snapshot / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            shutil.copy2(path, destination)
    products = [json.loads(s) for s in Path("artifacts/search/clip_hnsw_full/products.jsonl").read_text(encoding="utf-8").splitlines()]
    with Path("data/products.csv").open(encoding="utf-8-sig", newline="") as stream:
        source = {r["article_id"]: r for r in csv.DictReader(stream)}
    mismatches = {field: sum(p[field] != source[p["product_id"]]["graphical_appearance" if field == "pattern" else field]
                             for p in products) for field in FIELDS}
    old_families = set()
    for path in (Path("data/search_eval/v2_auto/queries.jsonl"), Path("data/search_eval/v2_holdout_20261123/queries.jsonl")):
        old_families.update(json.loads(s).get("source_product_code", "") for s in path.read_text(encoding="utf-8").splitlines())
    rng = random.Random(42)
    shuffled = list(products)
    rng.shuffle(shuffled)
    selected, used = [], set()
    for split, count in (("valid", 160), ("test", 320)):
        for p in shuffled:
            family = source[p["product_id"]]["product_code"]
            if family in old_families or family in used or family_split(family) != split:
                continue
            # A singleton attribute combination is retained: report zero relevant
            # items after family exclusion rather than selecting only easy cases.
            used.add(family)
            selected.append({"query_id": f"v3-{split}-{sum(c['split'] == split for c in selected)+1:03}",
                             "intent_id": family, "split": split, "mode": "image", "variant": "catalog_photo",
                             "query_text": "", "source_product_id": p["product_id"], "source_product_code": family,
                             "image_filename": f"{p['product_id'][:3]}/{p['product_id']}.jpg",
                             "exclude_source_family": True,
                             "conditions": {"category": p["category_small"], "color": p["color"], "pattern": p["pattern"]},
                             "image_origin": "existing_catalog_photo", "unscorable_requirements": []})
            if sum(c["split"] == split for c in selected) == count:
                break
        if sum(c["split"] == split for c in selected) != count:
            raise ValueError("Insufficient independent photo families")
    folder.mkdir(parents=True, exist_ok=True)
    queries = folder / "queries.jsonl"
    queries.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in selected), encoding="utf-8")
    protocol = {"version": "v3-image-catalog-20261126", "seed": 42,
                "queries_sha256": file_hash(queries), "counts": dict(Counter(c["split"] for c in selected)),
                "family_split": "sha256(image-v3-seed42:product_code) mod 10; 0..7 train, 8 valid, 9 test",
                "split_scope": "Catalog photo families; independent of the existing temporal 8/1/1 behavior logs",
                "candidate_count": 300, "ridge_alphas": [0.1, 1.0, 10.0],
                "weights_category_color_pattern": [[0,0,0],[0.5,0,0],[0,0.5,0],[0,0,0.5],[0.25,0.5,0.25],[0.5,1,0.5],[0.5,0.5,0.5],[1,1,1]],
                "selection": "Select alpha/weights by valid NDCG@10, then MRR; evaluate test only after saving selection",
                "zero_relevant": "Include at zero; same product family removed from outputs and labels",
                "source_sha256": {str(p): file_hash(p) for p in (Path("data/products.csv"), Path("artifacts/search/clip_hnsw_full/products.index"), Path("artifacts/search/clip_hnsw_full/products.jsonl"))},
                "limitations": ["Existing catalog photos, not user-taken images", "Exact metadata agreement, not human style relevance", "Pattern is H&M graphical_appearance and includes texture/finish categories"]}
    (folder / "freeze.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8")
    prior = json.loads(Path("docs/search_improvements_20261123.json").read_text(encoding="utf-8"))["frozen_holdout"]["after"]["per_query"]
    old_cases = {c["query_id"]: c for c in map(json.loads, Path("data/search_eval/v2_holdout_20261123/queries.jsonl").read_text(encoding="utf-8").splitlines())}
    lookup = {p["product_id"]: p for p in products}
    errors = Counter()
    details = []
    for result in prior:
        if result["mode"] != "image":
            continue
        expected = lookup[old_cases[result["query_id"]]["source_product_id"]]
        for rank, pid in enumerate(result["ranked_product_ids"], 1):
            wrong = [f for f in FIELDS if expected[f] != lookup[pid][f]]
            errors.update(wrong)
            details.append({"query_id": result["query_id"], "rank": rank, "source_id": expected["product_id"],
                            "result_id": pid, "wrong_fields": wrong})
    audit = {"catalog_rows": len(products), "metadata_vs_source_mismatches": mismatches,
             "prior_image_result_count": len(details), "prior_top10_mismatch_counts": dict(errors),
             "new_query_categories": dict(Counter(lookup[c["source_product_id"]]["category_small"] for c in selected)),
             "details": details, "limits": "CSV alignment is checked; visual correctness of source labels has not been human verified."}
    Path("docs/search_image_error_audit_20261126.json").write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in audit.items() if k != "details"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
