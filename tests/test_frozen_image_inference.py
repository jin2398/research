"""The optional frozen image ranker imports independently of research code."""

import subprocess
import sys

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
