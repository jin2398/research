import numpy as np
import pytest
from PIL import Image
from transformers import CLIPImageProcessor

from src.search.clip_pixels import ClipPixels


@pytest.mark.parametrize("size", [
    (312, 469), (731, 422), (21, 13), (224, 224),
    (2000, 3000), (3000, 2000), (1777, 3000), (2200, 2200),
])
def test_pillow_path_matches_reference_tensor_exactly(size):
    width, height = size
    encoded = np.random.default_rng(42).integers(0, 256, (height, width, 3), dtype="uint8")
    reference = CLIPImageProcessor()
    faster = ClipPixels.from_processor(reference)
    assert faster is not None
    with Image.fromarray(encoded) as rgb:
        expected = reference(images=[rgb], return_tensors="np")["pixel_values"]
        actual = faster([rgb])
    np.testing.assert_array_equal(actual, expected)


def test_alternative_processor_geometry_uses_reference_path():
    processor = CLIPImageProcessor(size={"height": 256, "width": 224})
    assert ClipPixels.from_processor(processor) is None
