"""Paths to pinned search assets and shared ranking constants."""

from __future__ import annotations

from pathlib import Path
import numpy as np


_FIELDS = ("category_small", "color", "pattern")


_fashion_clip_rerank_FOLDER = Path("data/search_eval/image_fashion_clip_rerank_20261129")


_fashion_clip_attribute_rerank_MODEL = _fashion_clip_rerank_FOLDER / "attribute_models.pt"


_fashion_clip_pairs_FOLDER = Path("data/search_eval/image_fashion_clip_pairs_20261127")


_EMBEDDINGS = _fashion_clip_pairs_FOLDER / "fashion_vectors.npz"


_MODEL_DIR = Path("artifacts/search/model_cache/fashion-clip-2")


_MODEL_REVISION = "7e3ba62ce16b379a1ab479346b66f192e76f51b7"


_CACHE = _fashion_clip_rerank_FOLDER / "fashion_image_vectors.npz"


_PIN = "4977e3a54929eccf065ce449aeaf296f0e5cb6b28e8798c3c97d67cb2f6dafc9"


_PATTERNS = {"solid": "plain solid fabric", "all over pattern": "an all-over print", "front print": "a front print",
            "dot": "polka dots", "stripe": "stripes", "check": "a checkered pattern",
            "placement print": "a localized graphic print", "application/3d": "raised appliqué"}


_FOLDER = Path("data/search_eval/image_group_utility_20261129")


_aligned_tail_gain_FOLDER = _FOLDER / "aligned_tail_gain_20261202"


_ROOT = _FOLDER / "frozen_reference_20261202"


_anchored_pool_FOLDER = _ROOT / "anchored_pool"


_MODEL = _anchored_pool_FOLDER / "pool_model.npz"


_catalog_supervision_FOLDER = Path("data/search_eval/image_catalog_supervision_20261129")


_category_gate_FOLDER = _ROOT / "fashion_category_gate"


_color_calibration_FOLDER = _FOLDER / "color_calibration"


_MODEL_CACHE = _color_calibration_FOLDER / "color_models.pt"


_denim_guard_FOLDER = _ROOT / "denim_guard"


_denim_guard_MODEL = _denim_guard_FOLDER / "denim_guard.npz"


_denim_guard_PATTERNS = {"Denim", "Solid"}


_fashion_lora_FOLDER = _FOLDER / "fashion_lora"


_fashion_lora_lists_WEIGHTS = _fashion_lora_FOLDER / "vision_attention_lora_lists.pt"


_fashionsiglip_rank_MODEL_DIR = Path("artifacts/search/model_cache/marqo-fashionsiglip-int8")


_MODEL_FILES = ("vision_model_int8.onnx", "text_model_int8.onnx", "preprocessor_config.json", "tokenizer.json")


_fashionsiglip_rank_FOLDER = _ROOT / "fashion_siglip"


_MODEL_PATH = _FOLDER / "group_models.pt"


_CATALOG_MODEL = _catalog_supervision_FOLDER / "model.pt"


_rank_failure_mining_FOLDER = _fashion_lora_FOLDER / "failure_mining"


_WEIGHTS = _rank_failure_mining_FOLDER / "joint_caption_ranker.pt"


_local_pattern_match_FOLDER = _ROOT / "local_pattern_match"


_local_pattern_match_MODEL = _local_pattern_match_FOLDER / "model.npz"


_VIEW = ((.13, .14, .64, .61), (.36, .14, .87, .61), (.24, .27, .76, .73),
        (.13, .39, .64, .86), (.36, .39, .87, .86))


_DISCOUNT = 1. / np.log2(np.arange(2, 12))


_IDEAL = np.r_[0., _DISCOUNT.cumsum()]


_pattern_tail_gain_FOLDER = _ROOT / "pattern_tail"


_pool_photo_support_FOLDER = _ROOT / "pool_photo_support"


_pool_photo_support_MODEL = _pool_photo_support_FOLDER / "group_photo_support.npz"


_text_attribute_alignment_WEIGHTS = _rank_failure_mining_FOLDER / "attribute_text_alignment.pt"


_CONFIG_PATH = Path("config/search_full.yaml")
