import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from src.search.clip_faiss import ClipEncoder, SearchConfig


def test_onnx_missing_or_unverified_model_cannot_silently_activate(tmp_path):
    encoder = ClipEncoder.__new__(ClipEncoder)
    encoder.device = SimpleNamespace(type="cpu")
    encoder.model_name = "openai/clip-vit-base-patch32"
    encoder.dimension = 512
    with pytest.raises(FileNotFoundError):
        encoder.enable_onnx(tmp_path / "missing.onnx")
    path = tmp_path / "bad.onnx"
    path.write_bytes(b"not a model")
    path.with_suffix(".manifest.json").write_text(json.dumps({"validated": True, "sha256": "wrong",
        "model_name": encoder.model_name, "dimension": 512}))
    with pytest.raises(ValueError, match="provenance"):
        encoder.enable_onnx(path)


def test_numpy_onnx_output_is_normalized_like_the_torch_backend(tmp_path):
    path = tmp_path / "q.png"
    Image.new("RGB", (8, 8), "white").save(path)
    encoder = ClipEncoder.__new__(ClipEncoder)
    encoder.np = np
    encoder.processor = lambda **kwargs: {"pixel_values": SimpleNamespace(numpy=lambda: np.zeros((1, 3, 224, 224), dtype="float32"))}
    encoder.image_session = SimpleNamespace(run=lambda *args: [np.array([[3, 4]], dtype="float32")])
    assert np.allclose(encoder.encode_images([path]), [[.6, .8]])
    encoder.image_session = SimpleNamespace(run=lambda *args: [np.array([[0, 0]], dtype="float32")])
    with pytest.raises(ValueError, match="zero-length"):
        encoder.encode_images([path])


def test_image_cache_reuses_pixels_without_exposing_cached_vectors():
    encoder = ClipEncoder.__new__(ClipEncoder)
    encoder.np = np
    encoder.configure_query_cache(1)
    encoder.processor = lambda **kwargs: {
        "pixel_values": SimpleNamespace(numpy=lambda: np.array(
            [image.getpixel((0, 0)) for image in kwargs["images"]], dtype=np.float32
        ))
    }
    calls = []

    def run(_outputs, inputs):
        values = inputs["pixel_values"]
        calls.append(len(values))
        return [values]

    encoder.image_session = SimpleNamespace(run=run)
    with Image.new("RGB", (8, 8), (12, 0, 0)) as photo, Image.new("RGB", (8, 8), (0, 12, 0)) as other:
        first = encoder.encode_images([photo])
        first[:] = 0
        assert np.array_equal(encoder.encode_images([photo]), [[1, 0, 0]])
        assert np.array_equal(encoder.encode_images([other]), [[0, 1, 0]])
        assert np.array_equal(encoder.encode_images([photo]), [[1, 0, 0]])
        assert np.array_equal(encoder.encode_images([photo, other]), [[1, 0, 0], [0, 1, 0]])
        encoder.image_session = SimpleNamespace(run=lambda *_: [np.array([[0, 0, 12]], dtype=np.float32)])
        assert np.array_equal(encoder.encode_images([photo]), [[0, 0, 1]])
    assert calls == [1, 1, 1, 2]


def test_external_weights_are_verified_before_runtime_loading(tmp_path):
    encoder = ClipEncoder.__new__(ClipEncoder)
    encoder.device = SimpleNamespace(type="cpu")
    encoder.model_name = "openai/clip-vit-base-patch32"
    encoder.dimension = 512
    path = tmp_path / "vision.onnx"
    path.write_bytes(b"test graph")
    (tmp_path / "vision.weights.bin").write_bytes(b"tampered")
    manifest = {"validated": True, "sha256": sha256(path.read_bytes()).hexdigest(),
                "model_name": encoder.model_name, "dimension": 512,
                "weights_file": "vision.weights.bin", "weights_sha256": "wrong"}
    metadata = path.with_suffix(".manifest.json")
    metadata.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="external weights failed provenance"):
        encoder.enable_onnx(path)
    manifest["weights_file"] = "../outside.bin"
    metadata.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="external weights path"):
        encoder.enable_onnx(path)


def test_invalid_image_backend_is_rejected(tmp_path):
    config = Path("config/search_full.yaml").read_text(encoding="utf-8-sig")
    path = tmp_path / "search.yaml"
    path.write_text(config + "\nimage_backend: nonexistent\n", encoding="utf-8")
    with pytest.raises(ValueError, match="image_backend"):
        SearchConfig.from_yaml(path)
