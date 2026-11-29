"""Offline top-k retrieval metrics shared by search implementations."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable


@dataclass(frozen=True, slots=True)
class SearchMetrics:
    queries: int
    queries_without_relevant_catalog_items: int
    mrr: float
    ndcg_at_10: float
    recall_at_10: float


def reciprocal_rank(ranked_ids: Iterable[str], relevant_ids: set[str]) -> float:
    return next((1.0 / rank for rank, product_id in enumerate(ranked_ids, 1)
                 if product_id in relevant_ids), 0.0)


def ndcg_at_k(ranked_ids: Iterable[str], relevant_ids: set[str], k: int = 10) -> float:
    if k < 1 or not relevant_ids:
        return 0.0
    dcg = sum(1.0 / math.log2(rank + 1) for rank, product_id
              in enumerate(list(ranked_ids)[:k], 1) if product_id in relevant_ids)
    ideal = sum(1.0 / math.log2(rank + 1)
                for rank in range(1, min(k, len(relevant_ids)) + 1))
    return dcg / ideal


def evaluate_rankings(
    rows: Iterable[tuple[list[str], set[str]]], *, k: int = 10
) -> SearchMetrics:
    count = missing = 0
    mrr_total = ndcg_total = recall_total = 0.0
    for ranked_ids, relevant_ids in rows:
        count += 1
        missing += not relevant_ids
        top_ids = ranked_ids[:k]
        mrr_total += reciprocal_rank(top_ids, relevant_ids)
        ndcg_total += ndcg_at_k(top_ids, relevant_ids, k)
        if relevant_ids:
            recall_total += len(set(top_ids) & relevant_ids) / len(relevant_ids)
    if not count:
        raise ValueError("No evaluation queries")
    return SearchMetrics(
        queries=count,
        queries_without_relevant_catalog_items=missing,
        mrr=mrr_total / count,
        ndcg_at_10=ndcg_total / count,
        recall_at_10=recall_total / count,
    )
