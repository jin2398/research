"""The optional frozen image ranker imports independently of research code."""

import subprocess
import sys
from pathlib import PurePosixPath

import pytest


def test_frozen_search_imports_without_experiment_scripts():
    pytest.importorskip("scipy")
    check = """
import importlib.abc
import sys

class BlockExperimentImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "scripts" or fullname.startswith("scripts."):
            raise AssertionError(f"Search imports an experiment module: {fullname}")
        return None

sys.meta_path.insert(0, BlockExperimentImports())
from src.search.frozen_image_runtime import FrozenImageRuntime
assert callable(FrozenImageRuntime.search)
"""
    result = subprocess.run([sys.executable, "-c", check], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr


def test_windows_checkpoint_paths_are_comparable_on_linux(monkeypatch):
    from src.search import frozen_image_assets

    monkeypatch.setattr(frozen_image_assets, "Path", PurePosixPath)
    actual = frozen_image_assets.canonical_inputs({
        r"C:\work\scripts\experiment_image_joint_visual_attributes.py": "source-hash",
        r"artifacts\search\clip_hnsw_full\products.index": "index-hash",
        "docs/search_image_joint_visual_attributes_20261130.json": "report-hash",
    })
    assert actual == {
        "scripts/experiment_image_joint_visual_attributes.py": "source-hash",
        "artifacts/search/clip_hnsw_full/products.index": "index-hash",
        "docs/search_image_joint_visual_attributes_20261130.json": "report-hash",
    }
