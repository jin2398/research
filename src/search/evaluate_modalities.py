"""Controlled validation probes for English/Korean, image and hybrid retrieval.

Labels are catalog attributes, not human style judgments. Query source photos
come from validation events. All variants of the source product_code are
excluded from retrieved results and relevant sets to avoid identity matches.
These probes complement, rather than replace, the fixed 11,300-event test.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from src.evaluation.search_metrics import evaluate_rankings
from .catalog import load_catalog
from .clip_faiss import ClipFaissSearch, SearchConfig
from .query_text import CATEGORIES, COLORS, PATTERNS, normalize_query_text
from .relevance import AttributeRelevance, search_queries


def make_cases(products: dict[str, dict], source_csv: Path, catalog_ids: set[str],
               count: int, seed: int = 42) -> list[dict]:
    groups = defaultdict(list)
    seen = set()
    for event in search_queries(source_csv):
        product_id = event["query_product_id"]
        if product_id in seen or product_id not in catalog_ids:
            continue
        seen.add(product_id)
        product = products[product_id]
        category, color, pattern = (product["category_small"], product["color"],
                                    product["graphical_appearance"])
        if category not in CATEGORIES or color not in COLORS or pattern not in PATTERNS:
            continue
        terms = (COLORS[color], PATTERNS[pattern], CATEGORIES[category])
        groups[category].append({
            "case_id": f"validation-{product_id}",
            "source_event_id": event["event_id"],
            "source_timestamp": event["timestamp"],
            "source_product_id": product_id,
            "source_product_code": product["product_code"],
            "text_ko": " ".join(term[0] for term in terms),
            "text_en": " ".join(term[1] for term in terms),
            "query_category_small": category,
            "query_color": color,
            "query_pattern": pattern,
        })
    rng = random.Random(seed)
    categories = sorted(groups)
    rng.shuffle(categories)
    for rows in groups.values():
        rng.shuffle(rows)
    selected = []
    while len(selected) < count:
        previous = len(selected)
        for category in categories:
            if groups[category]:
                selected.append(groups[category].pop())
                if len(selected) == count:
                    break
        if len(selected) == previous:
            break
    if not selected:
        raise ValueError("No validation query photos match the supported vocabulary/catalog")
    return selected


def retrieve(engine, vectors, excluded_sets: list[set[str]], k: int = 10):
    if len(vectors) != len(excluded_sets):
        raise ValueError("Every query vector requires its own exclusion set")
    rows, examples = [], []
    for vector, excluded in zip(vectors, excluded_sets):
        scores, positions = engine.index.search(
            vector.reshape(1, -1), min(engine.index.ntotal, k + len(excluded)))
        results = []
        for score, position in zip(scores[0], positions[0]):
            if position < 0:
                continue
            product = engine.products[int(position)]
            if product["product_id"] in excluded:
                continue
            results.append({"product_id": product["product_id"],
                            "name": product["name"], "score": float(score)})
            if len(results) == k:
                break
        rows.append([row["product_id"] for row in results])
        examples.append(results)
    return rows, examples


def evaluate(config: SearchConfig, source_csv: Path, queries_path: Path,
             *, count: int = 60, threads: int = 4,
             manual_queries: Path | None = None,
             latency_output: Path | None = None) -> dict:
    import faiss
    import numpy as np
    import torch

    torch.set_num_threads(threads)
    faiss.omp_set_num_threads(threads)
    engine = ClipFaissSearch(config)
    catalog, _ = load_catalog(config.products_csv, config.features_csv,
                              config.image_root, limit=engine.index.ntotal)
    if [item.product_id for item in catalog] != [row["product_id"] for row in engine.products]:
        raise ValueError("Index metadata does not match the source catalog order")
    catalog_ids = {item.product_id for item in catalog}
    with config.products_csv.open(encoding="utf-8-sig", newline="") as handle:
        products = {row["article_id"]: row for row in csv.DictReader(handle)}
    if queries_path.exists():
        cases = [json.loads(line) for line in queries_path.read_text(encoding="utf-8").splitlines()
                 if line.strip()]
    else:
        cases = make_cases(products, source_csv, catalog_ids, count)
        queries_path.parent.mkdir(parents=True, exist_ok=True)
        queries_path.write_text("".join(json.dumps(case, ensure_ascii=False) + "\n"
                                        for case in cases), encoding="utf-8")
    if not cases:
        raise ValueError("Diagnostic query set is empty")
    groups = defaultdict(set)
    for product_id in catalog_ids:
        groups[products[product_id]["product_code"]].add(product_id)
    excluded = [groups[case["source_product_code"]] for case in cases]
    judgments = AttributeRelevance(catalog)
    relevant = [judgments.relevant_ids(case) - blocked
                for case, blocked in zip(cases, excluded)]

    def encode_texts(texts, normalize=False):
        return np.concatenate([
            engine.encoder.encode_texts(texts[start:start + config.batch_size],
                                         normalize=normalize)
            for start in range(0, len(texts), config.batch_size)
        ])

    vectors = {
        "english": encode_texts([case["text_en"] for case in cases]),
        "korean_raw": encode_texts([case["text_ko"] for case in cases]),
        "korean_normalized": encode_texts([case["text_ko"] for case in cases], True),
    }
    image_paths = [config.image_root / case["source_product_id"][:3]
                   / (case["source_product_id"] + ".jpg") for case in cases]
    vectors["image"] = np.concatenate([
        engine.encoder.encode_images(image_paths[start:start + config.batch_size])
        for start in range(0, len(image_paths), config.batch_size)
    ])
    weight = config.hybrid_text_weight
    for mode in ("korean_raw", "korean_normalized"):
        mixed = weight * vectors[mode] + (1 - weight) * vectors["image"]
        norms = np.linalg.norm(mixed, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise ValueError("Hybrid vector has zero norm")
        vectors["hybrid_" + mode] = np.ascontiguousarray(mixed / norms, dtype="float32")
    metrics, results = {}, {}
    for mode, features in vectors.items():
        ranked, preview = retrieve(engine, features, excluded)
        metrics[mode] = asdict(evaluate_rankings(zip(ranked, relevant)))
        results[mode] = preview
    examples = []
    for position, case in enumerate(cases):
        examples.append({
            **case, "normalized_text": normalize_query_text(case["text_ko"]),
            "excluded_product_count": len(excluded[position]),
            "relevant_catalog_count": len(relevant[position]),
            "results": {
                mode: [{**product, "is_attribute_relevant": product["product_id"] in relevant[position]}
                       for product in rows[position]] for mode, rows in results.items()
            },
        })
    manual_metrics, manual_examples = {}, []
    manual_cases = (json.loads(manual_queries.read_text(encoding="utf-8"))["cases"]
                    if manual_queries else [])
    if manual_cases:
        manual_relevant = [
            {item.product_id for item in catalog
             if item.category_small == case["category_small"]
             and (not case["colors"] or item.color in case["colors"])
             and (not case["patterns"] or item.pattern in case["patterns"])}
            for case in manual_cases
        ]
        manual_results = {}
        for mode, normalize in (("korean_raw", False), ("korean_normalized", True)):
            features = encode_texts([case["query"] for case in manual_cases], normalize)
            ranked, preview = retrieve(engine, features, [set() for _ in manual_cases])
            manual_metrics[mode] = asdict(evaluate_rankings(zip(ranked, manual_relevant)))
            manual_results[mode] = preview
        manual_examples = [
            {**case, "normalized_text": normalize_query_text(case["query"]),
             "relevant_catalog_count": len(manual_relevant[position]),
             "results": {
                 mode: [{**product, "is_attribute_relevant": product["product_id"]
                         in manual_relevant[position]} for product in rows[position]]
                 for mode, rows in manual_results.items()}}
            for position, case in enumerate(manual_cases)
        ]
    # Exercise the actual public search adapter in all three modes as well.
    first = cases[0]
    image = str(image_paths[0])
    contracts = {}
    for mode, inputs in {"text": {"query_text": first["text_ko"]},
                         "image": {"query_image_path": image},
                         "hybrid": {"query_text": first["text_ko"],
                                    "query_image_path": image}}.items():
        output = engine.search(**inputs, top_k=10)
        valid = (output["search_type"] == mode
                 and set(output) == {"search_type", "results", "latency_ms", "total_count"}
                 and output["total_count"] == len(output["results"])
                 and 0 < len(output["results"]) <= 10
                 and all(set(row) == {"product_id", "name", "score", "price"}
                         and -1 <= row["score"] <= 1 and isinstance(row["price"], int)
                         for row in output["results"]))
        if not valid:
            raise AssertionError(f"Public search contract failed for {mode}")
        contracts[mode] = {"passed": valid, "response": output}
    manifest = json.loads((config.artifacts_dir / "manifest.json").read_text(encoding="utf-8"))
    if latency_output:
        if not manual_cases:
            raise ValueError("Korean latency benchmark requires manual queries")
        from scripts.benchmark_search_latency import measure_latency
        latency = measure_latency(engine, vary_inputs=True,
                                  query_texts=[case["query"] for case in manual_cases])
        latency_output.parent.mkdir(parents=True, exist_ok=True)
        latency_output.write_text(json.dumps(latency, ensure_ascii=False, indent=2),
                                  encoding="utf-8")
    return {
        "evaluation_kind": "controlled_validation_attribute_probes",
        "not_the_official_fixed_test": True,
        "index_products": engine.index.ntotal,
        "partial_build": manifest["partial_build"],
        "query_source": str(source_csv), "query_set": str(queries_path),
        "query_set_sha256": hashlib.sha256(queries_path.read_bytes()).hexdigest(),
        "seed": 42, "cases": len(cases),
        "categories": len({case["query_category_small"] for case in cases}),
        "judgment": "same category/color/pattern; exclude every source product_code variant",
        "language_scope": "dictionary-supported attribute phrases, not unrestricted Korean",
        "normalizer_enabled_in_public_search": config.normalize_korean_text,
        "normalizer_matches_english_reference": all(
            normalize_query_text(case["text_ko"]) == case["text_en"] for case in cases),
        "metrics": metrics, "contract_checks": contracts, "examples": examples,
        "manual_queries": str(manual_queries) if manual_queries else None,
        "manual_metrics": manual_metrics, "manual_examples": manual_examples,
        "korean_latency_report": str(latency_output) if latency_output else None,
        "limitations": [
            "Attribute rules do not establish human judgments of style, fit or satisfaction.",
            "Source photos are catalog photos from validation events, not external user uploads.",
            "Cases are stratified by category within dictionary/catalog coverage.",
            "Korean normalization is a finite vocabulary bridge; unknown words are retained.",
            "Manual-query attributes in unjudged_attributes (e.g. fit/sleeve) are not scored.",
            "Runtime of this diagnostic is not a latency benchmark.",
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/search.yaml"))
    parser.add_argument("--source", type=Path, default=Path("data/splits/valid.csv"))
    parser.add_argument("--queries", type=Path,
                        default=Path("data/search_eval/pilot_validation.jsonl"))
    parser.add_argument("--output", type=Path,
                        default=Path("docs/search_modalities_pilot.json"))
    parser.add_argument("--count", type=int, default=60)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--manual-queries", type=Path,
                        default=Path("data/search_eval/korean_queries.json"))
    parser.add_argument("--latency-output", type=Path,
                        help="Benchmark Korean requests after diagnostic evaluation")
    parser.add_argument("--summary-output", type=Path,
                        help="Write the combined full-catalog report after all measurements")
    parser.add_argument("--wait-for-pipeline", type=Path,
                        help="Wait for the existing build/quality/latency job to finish first")
    args = parser.parse_args()
    if args.count < 1 or args.threads < 1:
        parser.error("count and threads must be positive")
    if args.wait_for_pipeline:
        print(f"Waiting for pipeline: {args.wait_for_pipeline}", flush=True)
        while True:
            status = json.loads(args.wait_for_pipeline.read_text(encoding="utf-8"))
            if status["state"] == "completed":
                break
            if status["state"] in {"failed", "interrupted"}:
                raise RuntimeError(f"Required pipeline did not complete: {status}")
            time.sleep(10)
    report = evaluate(SearchConfig.from_yaml(args.config), args.source, args.queries,
                      count=args.count, threads=args.threads,
                      manual_queries=args.manual_queries, latency_output=args.latency_output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if args.summary_output:
        from scripts.summarize_search_results import write_report
        write_report(args.summary_output)
    print(json.dumps({key: value for key, value in report.items()
                      if key not in {"examples", "contract_checks", "manual_examples"}},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
