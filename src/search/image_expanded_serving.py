"""Load the newest verified image ranker and fall back to its predecessor."""

from __future__ import annotations

import json
import logging
import os

import numpy as np

from .image_attribute_retrieval import AttributeCatalog, ExpandedImageRanking
from .review_dataset import file_hash

logger = logging.getLogger(__name__)


def load_expanded_ranker(directory, products, color_prior, baseline):
    marker = directory / "image_expanded_ranking.json"
    if not marker.is_file():
        return None
    model = directory.parent / "image_attribute_classifier_v7.npz"
    try:
        manifest = json.loads(marker.read_text(encoding="utf-8"))
        checks = {model: "classifier_sha256", model.with_suffix(".json"): "classifier_manifest_sha256",
                  directory / "image_pair_ranking.json": "baseline_sha256"}
        if manifest["validated"] is not True or any(file_hash(p) != manifest[key] for p, key in checks.items()):
            raise ValueError("Expanded image ranking files do not match their verification")
        catalog = AttributeCatalog.load(model, directory, products, color_prior, baseline)
        return ExpandedImageRanking(catalog, **manifest["settings"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logger.warning("Expanded image candidate ranking inactive: %s", exc)
        return None


def load_joint_ranker(directory, expanded):
    marker = directory / "image_joint_ranking.json"
    if not marker.is_file():
        return None
    model = directory.parent / "image_group_ranking_v8.npz"
    try:
        record = json.loads(marker.read_text(encoding="utf-8"))
        checks = {model: "model_sha256", model.with_suffix(".json"): "manifest_sha256",
                  directory / "image_expanded_ranking.json": "baseline_sha256"}
        if record["validated"] is not True or any(file_hash(p) != record[key] for p, key in checks.items()):
            raise ValueError("Joint image ranking files do not match their verification")
        from .image_group_ranking import GroupEvidence, JointImageRanking

        policy = {key: getattr(expanded, key) for key in ("blend", "protection", "min_confidence", "margin")}
        evidence = GroupEvidence(expanded.catalog, policy)
        with np.load(model, allow_pickle=False) as saved:
            return JointImageRanking(evidence, saved["scales"], saved["coefficients"], **record["settings"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logger.warning("Joint image group ranking inactive: %s", exc)
        return None


def load_shortlist_ranker(directory, joint):
    marker = directory / "image_shortlist_ranking.json"
    if not marker.is_file():
        return None
    model = directory.parent / "image_shortlist_v9.npz"
    try:
        record = json.loads(marker.read_text(encoding="utf-8"))
        checks = {model: "model_sha256", model.with_suffix(".json"): "manifest_sha256",
                  directory / "image_joint_ranking.json": "baseline_sha256"}
        if record["validated"] is not True or any(file_hash(p) != record[key] for p, key in checks.items()):
            raise ValueError("Shortlist ranking files do not match their verification")
        from .image_shortlist_ranking import GroupProbability, ShortlistRanking

        with np.load(model, allow_pickle=False) as saved:
            return ShortlistRanking(joint, GroupProbability(saved), **record["settings"])
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logger.warning("Image shortlist ranking inactive: %s", exc)
        return None


def load_image_ranker(directory, products):
    from .image_color_ranking import ImageColorRanking
    from .image_final_ranking import load_final_image_ranking

    color = ImageColorRanking.from_verified_artifact(directory, products)
    if color is None or os.getenv("SEARCH_IMAGE_PAIR_RERANK", "1") != "1":
        return color
    pair = load_final_image_ranking(directory, products, color.prior)
    if pair is None or os.getenv("SEARCH_IMAGE_EXPANDED_RERANK", "1") != "1":
        return pair or color
    expanded = load_expanded_ranker(directory, products, color.prior, pair)
    if expanded is None or os.getenv("SEARCH_IMAGE_JOINT_RERANK", "1") != "1":
        return expanded or pair
    joint = load_joint_ranker(directory, expanded)
    if joint is None or os.getenv("SEARCH_IMAGE_SHORTLIST_RERANK", "1") != "1":
        return joint or expanded
    return load_shortlist_ranker(directory, joint) or joint
