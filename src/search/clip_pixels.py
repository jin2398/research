"""PIL preprocessing with the same resize, crop and float32 values as CLIP."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from PIL import Image


class ClipPixels:
    def __init__(self, processor):
        self.shortest = processor.size["shortest_edge"]
        self.crop_height = processor.crop_size["height"]
        self.crop_width = processor.crop_size["width"]
        self.resample = processor.resample
        # Match Transformers: rescale in float64, then normalize in float32.
        scaled = (np.arange(256, dtype="float64") * processor.rescale_factor).astype("float32")
        mean = np.asarray(processor.image_mean, dtype="float32")
        std = np.asarray(processor.image_std, dtype="float32")
        self.normalized = (scaled[:, None] - mean) / std

    @classmethod
    def from_processor(cls, processor) -> ClipPixels | None:
        from transformers import CLIPImageProcessor

        if type(processor) is not CLIPImageProcessor:
            return None
        if not all((processor.do_resize, processor.do_center_crop,
                    processor.do_rescale, processor.do_normalize)):
            return None
        shortest = processor.size.get("shortest_edge", 0)
        if not 0 < max(processor.crop_size.values()) <= shortest:
            return None
        if len(processor.image_mean) != 3 or len(processor.image_std) != 3:
            return None
        return cls(processor)

    def __call__(self, images: list[Image.Image]) -> NDArray[np.float32]:
        batch = np.empty((len(images), 3, self.crop_height, self.crop_width), dtype="float32")
        for row, image in zip(batch, images):
            width, height = image.size
            if width <= height:
                size = self.shortest, int(self.shortest * height / width)
            else:
                size = int(self.shortest * width / height), self.shortest
            left = (size[0] - self.crop_width) // 2
            top = (size[1] - self.crop_height) // 2
            with image.resize(size, self.resample) as resized:
                with resized.crop((left, top, left + self.crop_width, top + self.crop_height)) as cropped:
                    pixels = np.asarray(cropped)
            for channel in range(3):
                row[channel] = self.normalized[pixels[:, :, channel], channel]
        return batch
