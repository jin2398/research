"""Evaluate text-to-image CLIP retrieval on the fixed test search events."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from src.evaluation.search_metrics import evaluate_rankings, reciprocal_rank

from .catalog import load_catalog
from .clip_faiss import ClipFaissSearch, SearchConfig
from .relevance import AttributeRelevance, search_queries


def evaluate(config: SearchConfig, test_csv: Path) -> dict[str, object]:
    engine = ClipFaissSearch(config)
    products, _ = load_catalog(config.products_csv, config.features_csv,
                               config.image_root, limit=engine.index.ntotal)
    if [product.product_id for product in products] != [
        row["product_id"] for row in engine.products
    ]:
        raise ValueError("Saved index order differs from current product catalog")
    judgments = AttributeRelevance(products)
    queries = list(search_queries(test_csv))
    texts = list(dict.fromkeys(row["search_query"].strip() for row in queries))
    ranked_by_text: dict[str, list[str]] = {}
    for start in range(0, len(texts), config.batch_size):
        batch = texts[start:start + config.batch_size]
        vectors = engine.encoder.encode_texts(batch)
        _, numbers = engine.index.search(vectors, 10)
        for text, positions in zip(batch, numbers):
            ranked_by_text[text] = [engine.products[int(number)]["product_id"]
                                    for number in positions if number >= 0]

    rows: list[tuple[list[str], set[str]]] = []
    exact_target_rr = 0.0
    missing_targets = 0
    for query in queries:
        ranked = ranked_by_text[query["search_query"].strip()]
        relevant = judgments.relevant_ids(query)
        rows.append((ranked, relevant))
        target = query["query_product_id"]
        missing_targets += target not in judgments.product_ids
        exact_target_rr += reciprocal_rank(ranked, {target})
    covered = [(ranked, relevant) for ranked, relevant in rows if relevant]
    manifest = json.loads((config.artifacts_dir / "manifest.json").read_text(
        encoding="utf-8"))
    return {
        "method": "CLIP_text_to_image_HNSW",
        "index_products": engine.index.ntotal,
        "partial_build": manifest["partial_build"],
        "normalize_korean_text": config.normalize_korean_text,
        "split": str(test_csv),
        "seed": 42,
        "judgment": "same category_small and every explicitly queried color/pattern",
        "metrics": asdict(evaluate_rankings(rows)),
        "covered_query_metrics": asdict(evaluate_rankings(covered)),
        "exact_target_mrr_at_10_diagnostic": exact_target_rr / len(rows),
        "exact_target_missing_from_catalog": missing_targets,
        "unique_query_texts": len(texts),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("config/search.yaml"))
    parser.add_argument("--test", type=Path, default=Path("data/splits/test.csv"))
    parser.add_argument("--output", type=Path,
                        default=Path("docs/search_clip_pilot.json"))
    args = parser.parse_args()
    report = evaluate(SearchConfig.from_yaml(args.config), args.test)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2),
                           encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
