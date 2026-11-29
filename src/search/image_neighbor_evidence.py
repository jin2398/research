"""Conservative attribute voting among visually close catalog candidates."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from .image_attributes import FIELDS


class ImageNeighborEvidence:
    """Use nearby candidates' metadata to supplement image similarity.

    The candidate row indices address the same catalog order as FAISS. A
    candidate's attribute gets a boost when it is more common in close visual
    neighbors than in the full shortlist. Each candidate is excluded from
    both distributions used to score it.
    """

    def __init__(self, products: Sequence[Mapping[str, object]]) -> None:
        self.catalog_size = len(products)
        self.codes = np.empty((self.catalog_size, len(FIELDS)), dtype=np.int32)
        for index, field in enumerate(FIELDS):
            names: dict[str, int] = {"": 0}
            for row, product in enumerate(products):
                value = str(product.get(field) or "").strip().casefold()
                self.codes[row, index] = names.setdefault(value, len(names))

    def components(
        self,
        positions: NDArray[np.integer],
        cosine: NDArray[np.floating],
        *,
        neighbors: int = 12,
        temperature: float = 0.03,
    ) -> NDArray[np.float32]:
        """Return aligned evidence columns for category, color, and pattern."""
        positions = np.asarray(positions)
        cosine = np.asarray(cosine, dtype=np.float32)
        if (positions.ndim != 1 or positions.shape != cosine.shape
                or not np.issubdtype(positions.dtype, np.integer)
                or np.any(positions < 0) or np.any(positions >= self.catalog_size)
                or len(np.unique(positions)) != len(positions) or not np.all(np.isfinite(cosine))):
            raise ValueError("Expected distinct catalog rows and finite cosine scores")
        if neighbors < 3 or not np.isfinite(temperature) or temperature <= 0:
            raise ValueError("Expected at least three neighbors and positive temperature")

        evidence = np.zeros((len(positions), len(FIELDS)), dtype=np.float32)
        # A useful background requires candidates beyond the voting neighbors.
        if len(positions) <= neighbors:
            return evidence
        closest = np.argsort(-cosine, kind="stable")[:neighbors]
        votes = np.exp((cosine[closest] - cosine[closest[0]]) / temperature)
        own_vote = np.zeros(len(positions), dtype=np.float64)
        own_vote[closest] = votes
        total_mass = votes.sum(dtype=np.float64)
        total_squares = np.square(votes, dtype=np.float64).sum()
        for field in range(len(FIELDS)):
            labels = self.codes[positions, field]
            nearby = labels[closest]
            # Empty metadata is excluded from the local and background estimates.
            known = labels != 0
            known_votes = votes[nearby != 0]
            mass = total_mass if len(known_votes) == len(votes) else known_votes.sum(dtype=np.float64)
            squares = total_squares if len(known_votes) == len(votes) else np.square(known_votes, dtype=np.float64).sum()
            if mass <= 0 or known.sum() < 3:
                continue

            prior = (np.bincount(labels)[labels] - 1) / (known.sum() - 1)
            local_mass = np.bincount(nearby, weights=votes, minlength=int(labels.max()) + 1)[labels]
            local_support = np.bincount(nearby[votes > 0], minlength=int(labels.max()) + 1)[labels]
            remaining_mass = mass - own_vote
            remaining_squares = squares - np.square(own_vote)
            usable = known & (remaining_mass > 1e-12) & (remaining_squares > 1e-12)
            usable &= local_support - (own_vote > 0) >= 2
            if not np.any(usable):
                continue

            local = (local_mass[usable] - own_vote[usable]) / remaining_mass[usable]
            effective_votes = remaining_mass[usable] ** 2 / remaining_squares[usable]
            confidence = (effective_votes - 1).clip(min=0) / (effective_votes + 2)
            evidence[usable, field] = (local - prior[usable]).clip(min=0) * confidence
        return evidence

    def rerank(
        self,
        positions: NDArray[np.integer],
        cosine: NDArray[np.floating],
        weights: Sequence[float],
        *,
        neighbors: int = 12,
        temperature: float = 0.03,
    ) -> tuple[NDArray[np.integer], NDArray[np.float32]]:
        """Return catalog rows and rank scores sorted by augmented similarity."""
        weights = np.asarray(weights, dtype=np.float32)
        if weights.shape != (len(FIELDS),) or not np.all(np.isfinite(weights)) or np.any(weights < 0):
            raise ValueError("Expected three finite, non-negative attribute weights")
        positions = np.asarray(positions)
        cosine = np.asarray(cosine, dtype=np.float32)
        if not np.any(weights):
            return positions, cosine
        scores = cosine + self.components(
            positions, cosine, neighbors=neighbors, temperature=temperature
        ) @ weights
        order = np.argsort(-scores, kind="stable")
        return positions[order], scores[order]
