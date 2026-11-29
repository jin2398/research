"""Relevance judgments for the simulator's short attribute queries."""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Iterator

from .catalog import CatalogItem


def normalize(value: str) -> str:
    return value.strip().casefold()


class AttributeRelevance:
    """Binary relevance: category plus each attribute stated in the query.

    The simulator can issue the same two-word query for many distinct items.
    Exact product ID alone would mark visually interchangeable items wrong, so
    attribute relevance is the primary metric.  Exact target MRR can be
    reported separately as a diagnostic.
    """

    def __init__(self, products: list[CatalogItem]) -> None:
        self.product_ids = {item.product_id for item in products}
        self.by_category: dict[str, set[str]] = defaultdict(set)
        self.by_color: dict[str, set[str]] = defaultdict(set)
        self.by_pattern: dict[str, set[str]] = defaultdict(set)
        for item in products:
            self.by_category[normalize(item.category_small)].add(item.product_id)
            self.by_color[normalize(item.color)].add(item.product_id)
            self.by_pattern[normalize(item.pattern)].add(item.product_id)

    def relevant_ids(self, query: dict[str, str]) -> set[str]:
        category = normalize(query["query_category_small"])
        result = self.by_category.get(category, set()).copy()
        color = normalize(query.get("query_color", ""))
        pattern = normalize(query.get("query_pattern", ""))
        if color:
            result.intersection_update(self.by_color.get(color, set()))
        if pattern:
            result.intersection_update(self.by_pattern.get(pattern, set()))
        return result


def search_queries(split_csv: Path) -> Iterator[dict[str, str]]:
    with split_csv.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["event_type"] == "search" and row["search_query"].strip():
                yield row
