"""Generate and score reproducible attribute diagnostics with no manual gates."""
from __future__ import annotations

import argparse
import csv
import json
import random
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from src.search.auto_evaluation import CatalogLabels, summarize
from src.search.clip_faiss import ClipFaissSearch, SearchConfig
from src.search.query_text import CATEGORIES, COLORS, PATTERNS
from src.search.review_dataset import file_hash, read_cases
from src.search.runtime import PRODUCTION_SETTINGS, RUNTIME_VERSION, TEXT_METHODS, TextSearchRuntime

FOLDER = Path("data/search_eval/v2_2_auto")
CATEGORIES_USED = ("Hoodie", "Dress", "Shirt", "Trousers", "Sneakers", "Skirt")


def sources(config: SearchConfig) -> tuple[list[dict], dict[str, str]]:
    products = [json.loads(line) for line in (config.artifacts_dir / "products.jsonl").read_text(encoding="utf-8").splitlines()]
    with config.products_csv.open(encoding="utf-8-sig", newline="") as handle:
        families = {r["article_id"]: r["product_code"] for r in csv.DictReader(handle)}
    return products, families


def make_cases(products: list[dict], families: dict[str, str], image_root: Path) -> list[dict]:
    rng, used_families, hybrid_conditions = random.Random(42), set(), set()
    cases = []
    for category in CATEGORIES_USED:
        groups = defaultdict(list)
        for p in products:
            if p["category_small"] == category and p["color"] in COLORS and p["pattern"] in PATTERNS:
                groups[p["color"], p["pattern"]].append(p)
        keys = [key for key, group in groups.items() if len({families[p['product_id']] for p in group}) >= 2]
        rng.shuffle(keys)
        selected = 0
        for color, pattern in keys:
            candidates = [p for p in groups[color, pattern] if families[p["product_id"]] not in used_families]
            rng.shuffle(candidates)
            source = next((p for p in candidates if (image_root / p['product_id'][:3] / (p['product_id']+'.jpg')).is_file()), None)
            if source is None:
                continue
            selected += 1
            pid, family = source["product_id"], families[source["product_id"]]
            used_families.add(family)
            split = "valid" if selected <= 2 else "test"
            ko_cat, en_cat = CATEGORIES[category]
            ko_color, _ = COLORS[color]
            ko_pattern, _ = PATTERNS[pattern]
            # Label values come from the task spec, never from the ranker's
            # query parser or its returned products.
            conditions = {"category": category, "color": color, "pattern": pattern}
            alternative = next(p["color"] for p in products if p["category_small"] == category
                               and p["color"] in COLORS and p["color"] != color)
            ko_other = COLORS[alternative][0]
            variants = (
                ("en_literal", f"{color} {pattern} {category}"),
                ("ko_literal", f"{ko_color} {ko_pattern} {ko_cat}"),
                ("ko_sentence", f"색은 {ko_color}, 무늬는 {ko_pattern}인 {ko_cat}를 찾아주세요"),
                ("en_sentence", f"Please show me {en_cat}, color {color}, pattern {pattern}."),
                ("ko_compound", f"{ko_color}{ko_pattern}{ko_cat}"),
                ("ko_negation", f"{ko_other}은 제외하고 {ko_color} {ko_pattern} {ko_cat}를 찾아줘"),
            )
            intent = f"{category}|{color}|{pattern}"
            prefix = f"A{len(used_families):02}"
            for variant, text in variants:
                conditions_here = dict(conditions)
                if variant == "ko_negation":
                    conditions_here["not_color"] = [alternative]
                cases.append({"query_id": f"{prefix}-{variant}", "intent_id": intent, "split": split,
                              "mode": "text", "variant": variant, "query_text": text,
                              "conditions": conditions_here, "exclude_source_family": False,
                              "source_product_code": "", "query_origin": "synthetic objective template",
                              "unscorable_requirements": []})
            base = {"intent_id": intent, "split": split, "source_product_id": pid,
                    "source_product_code": family, "exclude_source_family": True,
                    "image_filename": f"{pid[:3]}/{pid}.jpg", "image_origin": "existing_catalog_photo",
                    "query_origin": "synthetic objective template", "unscorable_requirements": []}
            cases.append(dict(base, query_id=f"{prefix}-image", mode="image", variant="catalog_photo",
                              query_text="", conditions=conditions))
            hybrid_color = next(p["color"] for p in products if p["category_small"] == category
                                and p["color"] in COLORS and p["color"] != color
                                and (category, p["color"], pattern) not in hybrid_conditions)
            hybrid_conditions.add((category, hybrid_color, pattern))
            cases.append(dict(base, query_id=f"{prefix}-hybrid", mode="hybrid", variant="color_change",
                              query_text=f"이 사진과 같은 종류의 {ko_cat}, 색상은 {COLORS[hybrid_color][0]}, 무늬는 {ko_pattern}로 찾아줘",
                              conditions={"category": category, "color": hybrid_color, "pattern": pattern}))
            if selected == 4:
                break
        if selected != 4:
            raise ValueError(f"Not enough covered product families for {category}")
    return cases


def validate(cases: list[dict]) -> None:
    ids, intents, families, texts = set(), {}, {}, {}
    for c in cases:
        if c["query_id"] in ids:
            raise ValueError("Duplicate case")
        ids.add(c["query_id"])
        for mapping, key in ((intents, c["intent_id"]), (families, c.get("source_product_code", "")),
                             (texts, " ".join(c["query_text"].casefold().split()))):
            if key and mapping.setdefault(key, c["split"]) != c["split"]:
                raise ValueError("Intent, source family or exact text overlaps validation/test")


def run(config_path: Path, folder: Path, from_run: bool = False, output: Path | None = None) -> dict:
    config = SearchConfig.from_yaml(config_path)
    products, families = sources(config)
    folder.mkdir(parents=True, exist_ok=True)
    queries_path = folder / "queries.jsonl"
    if not queries_path.exists():
        cases = make_cases(products, families, config.image_root)
        queries_path.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in cases), encoding="utf-8")
    cases = read_cases(queries_path)
    validate(cases)
    hashes = {str(p): file_hash(p) for p in (config_path, queries_path, config.artifacts_dir / "products.index",
              config.artifacts_dir / "products.jsonl", config.products_csv, Path("src/search/runtime.py"),
              Path("src/search/metadata_bm25.py"), Path("src/search/query_text.py"), Path("src/search/text_fusion.py"),
              Path("src/search/clip_faiss.py"), Path("src/search/clip_pixels.py"),
              Path("src/search/auto_evaluation.py"), Path(__file__))}
    hashes[str(Path("src/search/query_constraints.py"))] = file_hash(Path("src/search/query_constraints.py"))
    # Environment overrides are not captured by the YAML file hash.
    hashes["effective_image_backend"] = config.image_backend
    if config.image_backend == "onnx":
        manifest_path = config.onnx_model_path.with_suffix(".manifest.json")
        hashes[str(config.onnx_model_path)] = file_hash(config.onnx_model_path)
        hashes[str(manifest_path)] = file_hash(manifest_path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("weights_file"):
            weight = config.onnx_model_path.parent / manifest["weights_file"]
            if weight.parent.resolve() != config.onnx_model_path.parent.resolve():
                raise ValueError("External weights must be beside the ONNX graph")
            hashes[str(weight)] = file_hash(weight)
    for c in cases:
        if c.get("image_filename"):
            image = (config.image_root / c["image_filename"]).resolve()
            if not image.is_relative_to(config.image_root.resolve()):
                raise ValueError("Image path outside the configured image root")
            hashes[str(image)] = file_hash(image)
    labels = CatalogLabels(products, families)
    runs_path = folder / "rankings.json"
    if from_run:
        saved = json.loads(runs_path.read_text(encoding="utf-8"))
        if saved["source_sha256"] != hashes:
            raise ValueError("Frozen queries, code or source data changed; create a new version")
        rankings = saved["rankings"]
    else:
        engine = ClipFaissSearch(config)
        runtime = TextSearchRuntime(engine)
        rankings = {}
        for i, c in enumerate(cases, 1):
            if c.get("unscorable_requirements"):
                continue
            qid = c["query_id"]
            if c["mode"] == "text":
                # Match production CLIP retrieval depth for each method while
                # reusing its actual response across methods at the same depth.
                cache = {depth: engine.search(query_text=c["query_text"], top_k=depth)["results"]
                         for depth in (10, 50, 100)}
                rankings[qid] = {method: [pid for pid, score in runtime.rank(
                    c["query_text"], method=method, top_k=10,
                    clip_results=cache[10 if method == "clip" else 50 if method == "rrf" else 100])]
                    for method in TEXT_METHODS}
            else:
                count = min(1000, 10 + len(labels.excluded_ids(c)))
                image = str(config.image_root / c["image_filename"])
                if c["mode"] == "hybrid":
                    ordered = runtime.rank_hybrid(c["query_text"], image, count)
                    ranked = [pid for pid, score in ordered if pid not in labels.excluded_ids(c)][:10]
                else:
                    raw = engine.search(query_image_path=image, top_k=count)
                    ranked = [r["product_id"] for r in raw["results"] if r["product_id"] not in labels.excluded_ids(c)][:10]
                rankings[qid] = {"clip_image" if c["mode"] == "image" else "clip_hybrid": ranked}
            if i % 16 == 0:
                print(f"Retrieved {i}/{len(cases)} objective probes", flush=True)
        runs_path.write_text(json.dumps({"source_sha256": hashes, "rankings": rankings}, ensure_ascii=False), encoding="utf-8")
    report = summarize(cases, rankings, labels)
    report.update({"dataset_version": "v2.2-auto-attribute", "runtime_version": RUNTIME_VERSION,
                   "image_backend": config.image_backend,
                   "catalog_products": len(products), "query_cases": len(cases),
                   "independent_intent_groups": len({c['intent_id'] for c in cases}),
                   "settings": asdict(PRODUCTION_SETTINGS), "source_sha256": hashes,
                   "catalog_photo_sources": len({c['source_product_id'] for c in cases if c.get('source_product_id')}),
                   "reference_only_queries": "data/search_eval/v2/queries.jsonl (free-form draft; not automatically scored)",
                   "sampling": "4 distinct attribute intents per each of 6 categories; supported vocabulary, >=2 source families per base intent; seed=42"})
    # Versioned folder results preserve the historical v2.1 report.
    output = output or folder / "report.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    status = {key: report[key] for key in ("state", "dataset_version", "manual_review_required", "query_cases", "independent_intent_groups")}
    status["report"] = str(output)
    (folder / "status.json").write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(status, ensure_ascii=False, indent=2), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/search_full.yaml"))
    parser.add_argument("--folder", type=Path, default=FOLDER)
    parser.add_argument("--from-run", action="store_true", help="Re-score a hash-matching frozen retrieval without loading CLIP")
    parser.add_argument("--output", type=Path, help="Default: report.json inside the versioned data folder")
    args = parser.parse_args()
    run(args.config, args.folder, args.from_run, args.output)
