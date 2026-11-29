"""An inverted-index BM25 text-only baseline on the CLIP image catalog."""

from __future__ import annotations

import heapq
import math
import re
from collections import Counter, defaultdict

from .catalog import CatalogItem

TOKEN_RE = re.compile(r"[\w]+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    return TOKEN_RE.findall(text.casefold())


class BM25Index:
    def __init__(self, products: list[CatalogItem], *, k1: float = 1.5,
                 b: float = 0.75) -> None:
        if not products:
            raise ValueError("Cannot index an empty catalog")
        self.product_ids = [item.product_id for item in products]
        self.k1, self.b = k1, b
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.lengths: list[int] = []
        for number, item in enumerate(products):
            terms = tokenize(item.search_text)
            self.lengths.append(len(terms))
            for term, count in Counter(terms).items():
                self.postings[term].append((number, count))
        self.average_length = sum(self.lengths) / len(self.lengths)
        n = len(products)
        self.idf = {term: math.log1p((n - len(postings) + 0.5) /
                                     (len(postings) + 0.5))
                    for term, postings in self.postings.items()}

    def search(self, query: str, top_k: int = 10) -> list[str]:
        if top_k < 1:
            raise ValueError("top_k must be positive")
        scores: dict[int, float] = defaultdict(float)
        for term in set(tokenize(query)):
            for doc_id, frequency in self.postings.get(term, ()):
                length = self.lengths[doc_id]
                denominator = frequency + self.k1 * (
                    1 - self.b + self.b * length / self.average_length
                )
                scores[doc_id] += self.idf[term] * (
                    frequency * (self.k1 + 1) / denominator
                )
        best = heapq.nlargest(top_k, scores, key=lambda i: (scores[i], -i))
        return [self.product_ids[i] for i in best]
