"""Metadata-only text ranking shared by API and evaluation.

The historical description-based BM25 remains in bm25.py for v1 replay.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from .catalog import CatalogItem
from .clip_faiss import ImageSource
from .metadata_bm25 import BM25Index
from .query_text import normalize_query_text
from .text_fusion import AttributeMatcher, FusionSettings, fuse_rankings_scored
from .query_constraints import MetadataConditions, QueryConditionParser

PRODUCTION_SETTINGS = FusionSettings(100, 0.15, 60, True)
RUNTIME_VERSION = "explicit-conditions-v2.2"
TEXT_METHODS = ("bm25", "clip", "rrf", "attribute_bm25", "attribute_fusion")


class TextSearchRuntime:
    def __init__(self, engine: Any) -> None:
        self.engine = engine
        self.products = {str(row["product_id"]): row for row in engine.products}
        self.catalog = [CatalogItem(
            product_id=pid, name=str(row.get("name") or ""),
            price=int(row.get("price") or 0), image_path=Path("."),
            category_small=str(row.get("category_small") or ""),
            color=str(row.get("color") or ""), pattern=str(row.get("pattern") or ""),
            description="",
        ) for pid, row in self.products.items()]
        self.bm25 = BM25Index(self.catalog)
        self.attributes = AttributeMatcher(self.catalog)
        self.parser = QueryConditionParser()
        self.conditions = MetadataConditions(self.products)
        self.positions = {pid: i for i, pid in enumerate(self.products)}

    def _semantic_top(self, vector, allowed: set[str], top_k: int) -> list[tuple[str, float]]:
        """Exact CLIP dot products inside the metadata-allowed subset.

        HNSW stores the original float32 vectors; only needed rows are
        reconstructed. No index rebuild, full vector copy, or image re-encoding.
        """
        import numpy as np
        ordered = sorted(allowed, key=self.positions.__getitem__)
        if not ordered:
            return []
        positions = np.array([self.positions[pid] for pid in ordered], dtype="int64")
        vectors = self.engine.index.reconstruct_batch(positions)
        similarities = vectors @ vector.reshape(-1)
        best = np.argsort(-similarities, kind="stable")[:top_k]
        return [(ordered[int(i)], max(-1.0, min(1.0, float(similarities[i])))) for i in best]

    def rank_hybrid(self, query: str, image_path: ImageSource, top_k: int = 10) -> list[tuple[str, float]]:
        import numpy as np
        plan = self.parser.parse(query)
        if not plan.filterable:
            return [(str(r["product_id"]), float(r["score"])) for r in self.engine.search(
                query_text=query, query_image_path=image_path, top_k=top_k)["results"]]
        allowed = self.conditions.matching(plan)
        if not allowed:
            return []
        encoder = self.engine.encoder
        if getattr(encoder, "overlap_image_auxiliary", False):
            photo, text = encoder.encode_image_with(image_path, lambda: encoder.encode_texts([plan.semantic_text]))
        else:
            text = encoder.encode_texts([plan.semantic_text])
            photo = encoder.encode_images([image_path])
        weight = self.engine.config.hybrid_text_weight
        vector = weight * text + (1-weight) * photo
        norm = float(np.linalg.norm(vector))
        if not norm:
            raise ValueError("Hybrid query has zero-length embedding")
        return self._semantic_top(vector/norm, allowed, top_k)

    def lexical_query(self, query: str) -> str:
        return normalize_query_text(query) if self.engine.config.normalize_korean_text else query

    def rank(self, query: str, *, method: str = "attribute_fusion", top_k: int = 10,
             settings: FusionSettings | None = None,
             clip_results: list[dict] | None = None) -> list[tuple[str, float]]:
        if method not in TEXT_METHODS or not query.strip() or not 1 <= top_k <= 100:
            raise ValueError("Invalid method, empty query, or top_k outside [1, 100]")
        query = query.strip()
        text = self.lexical_query(query)
        if method == "bm25":
            return [(pid, 1 / rank) for rank, pid in enumerate(self.bm25.search(text, top_k), 1)]
        if method == "clip":
            results = (clip_results if clip_results is not None else
                       self.engine.search(query_text=query, top_k=top_k)["results"])
            return [(str(row["product_id"]), float(row["score"])) for row in results[:top_k]]
        if settings is None:
            settings = {"rrf": FusionSettings(50, 0.3, 10, False),
                        "attribute_bm25": FusionSettings(100, 0, 10, True),
                        "attribute_fusion": PRODUCTION_SETTINGS}[method]
        plan = self.parser.parse(query)
        if settings.match_attributes and plan.filterable:
            allowed = self.conditions.matching(plan)
            if not allowed:
                return []
            bm25 = self.bm25.search(plan.semantic_text, settings.depth, allowed_ids=allowed)
            if not settings.clip_weight:
                return [(pid, round(1/rank, 5)) for rank, pid in enumerate(bm25[:top_k], 1)]
            # The lightweight test adapter and non-FAISS integrations can use
            # their returned candidates; the full engine searches the subset.
            if hasattr(self.engine, "index") and hasattr(self.engine, "encoder"):
                vector = self.engine.encoder.encode_texts([plan.semantic_text])
                clip = [pid for pid, _ in self._semantic_top(vector, allowed, settings.depth)]
            else:
                rows = self.engine.search(query_text=plan.semantic_text, top_k=settings.depth)["results"]
                clip = [str(r["product_id"]) for r in rows if str(r["product_id"]) in allowed]
            return fuse_rankings_scored(bm25, clip, settings, top_k=top_k)
        bm25 = self.bm25.search(text, settings.depth)
        clip = []
        if settings.clip_weight:
            rows = (clip_results if clip_results is not None else
                    self.engine.search(query_text=query, top_k=settings.depth)["results"])
            clip = [str(row["product_id"]) for row in rows[:settings.depth]]
        penalties = self.attributes.penalties(text, bm25 + clip) if settings.match_attributes else None
        return fuse_rankings_scored(bm25, clip, settings, penalties, top_k=top_k)
