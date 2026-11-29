"""Run the BM25 baseline on the fixed time-split search test set.

Example:
    python -m src.search.benchmark --image-root E:/research_image/images
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path

from src.evaluation.search_metrics import evaluate_rankings, reciprocal_rank

from .bm25 import BM25Index
from .catalog import load_catalog
from .relevance import AttributeRelevance, search_queries


def run_baseline(
    products_csv: Path,
    features_csv: Path,
    image_root: Path,
    test_csv: Path,
    *,
    limit: int | None = None,
) -> dict[str, object]:
    products, catalog_stats = load_catalog(
        products_csv, features_csv, image_root, limit=limit
    )
    if not products:
        raise ValueError("No products have both an image and a price")
    bm25 = BM25Index(products)
    relevance = AttributeRelevance(products)
    cached_results: dict[str, list[str]] = {}
    evaluation_rows: list[tuple[list[str], set[str]]] = []
    exact_rr = 0.0
    missing_targets = 0
    for query in search_queries(test_csv):
        text = query["search_query"].strip()
        if text not in cached_results:
            cached_results[text] = bm25.search(text, top_k=10)
        ranked = cached_results[text]
        evaluation_rows.append((ranked, relevance.relevant_ids(query)))
        target = query["query_product_id"]
        missing_targets += target not in relevance.product_ids
        exact_rr += reciprocal_rank(ranked, {target})

    metrics = evaluate_rankings(evaluation_rows)
    covered_rows = [(ranked, relevant) for ranked, relevant in evaluation_rows
                    if relevant]
    return {
        "method": "BM25_text_only",
        "catalog": asdict(catalog_stats),
        "split": str(test_csv),
        "seed": 42,
        "judgment": "same category_small and every explicitly queried color/pattern",
        "metrics": asdict(metrics),
        "covered_query_metrics": asdict(evaluate_rankings(covered_rows)),
        "exact_target_mrr_at_10_diagnostic": exact_rr / metrics.queries,
        "exact_target_missing_from_catalog": missing_targets,
        "unique_query_texts": len(cached_results),
        "bm25": {"k1": bm25.k1, "b": bm25.b},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--products", type=Path, default=Path("data/products.csv"))
    parser.add_argument("--features", type=Path,
                        default=Path("data/product_features.csv"))
    parser.add_argument("--image-root", type=Path,
                        default=os.environ.get("SEARCH_IMAGE_ROOT"))
    parser.add_argument("--test", type=Path, default=Path("data/splits/test.csv"))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path,
                        default=Path("docs/search_baseline.json"))
    args = parser.parse_args()
    if args.image_root is None:
        parser.error("--image-root or SEARCH_IMAGE_ROOT is required")
    report = run_baseline(args.products, args.features, args.image_root,
                          args.test, limit=args.limit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
