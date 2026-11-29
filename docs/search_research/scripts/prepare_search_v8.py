"""Freeze a fresh, unused image test set before using v7 for development."""

from pathlib import Path

from scripts.prepare_search_v7 import CONFIG_PATH, FOLDER as V7, PRIOR_PATHS, V6, freeze

FOLDER = Path("data/search_eval/v8_image_20261127")


if __name__ == "__main__":
    freeze(FOLDER, {"test": 500}, (*PRIOR_PATHS, V6 / "test/queries.jsonl",
          V7 / "valid/queries.jsonl", V7 / "test/queries.jsonl"), "v8-image-catalog-20261127")
