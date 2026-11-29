"""A small encoder for direct comparison of garment-region patches."""

from __future__ import annotations

import json

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F

from .review_dataset import file_hash

PATCH_SIZE = 40
REGIONS = ((.15, .17, .85, .87), (.28, .28, .72, .72))


def image_patches(photo: Image.Image) -> np.ndarray:
    """Produce two central crops while keeping the original aspect ratio."""
    width, height = photo.size
    buffers = []
    for region in REGIONS:
        left, upper, right, lower = (region[0]*width, region[1]*height,
                                     region[2]*width, region[3]*height)
        # Use a square box within each region so stripes are not stretched.
        length = min(right-left, lower-upper)
        center_x, center_y = (left+right)/2, (upper+lower)/2
        box = (center_x-length/2, center_y-length/2, center_x+length/2, center_y+length/2)
        # Resize the region directly; no temporary image assets are stored.
        with photo.resize((PATCH_SIZE, PATCH_SIZE), Image.Resampling.BICUBIC, box=box) as scaled:
            with scaled.convert("RGB") as rgb:
                buffers.append(np.asarray(rgb).copy())
    return np.stack(buffers)


class PatchEncoder(nn.Module):
    def __init__(self, pattern_count):
        super().__init__()
        self.first = nn.Sequential(nn.Conv2d(3, 12, 5, 2, 2), nn.BatchNorm2d(12), nn.ReLU())
        self.middle = nn.Sequential(nn.Conv2d(12, 20, 3, 2, 1), nn.BatchNorm2d(20), nn.ReLU())
        self.final = nn.Sequential(nn.Conv2d(20, 24, 3, 2, 1), nn.BatchNorm2d(24), nn.ReLU())
        self.projection = nn.Linear(12*2 + 20*2 + 24*2, 48)
        self.classifier = nn.Linear(48, pattern_count)

    def forward(self, crops):
        images, patches = crops.shape[:2]
        pixels = crops.reshape(-1, PATCH_SIZE, PATCH_SIZE, 3).permute(0, 3, 1, 2).contiguous()
        pixels = pixels.float() / 255
        # Hard-negative pairs already share base color. Local contrast carries
        # the pattern signal, so remove the patch's overall color offset.
        pixels = (pixels - pixels.mean(dim=(2, 3), keepdim=True)) * 3
        first = self.first(pixels)
        middle = self.middle(first)
        final = self.final(middle)
        stats = []
        for feature in (first, middle, final):
            stats.extend((feature.mean(dim=(2, 3)), feature.amax(dim=(2, 3))))
        pooled = torch.cat(stats, dim=1).reshape(images, patches, -1).mean(1)
        projected = self.projection(pooled)
        return F.normalize(projected, dim=-1), self.classifier(projected)


def load_patch_encoder(weight_file):
    manifest = json.loads(weight_file.with_suffix(".json").read_text(encoding="utf-8"))
    if manifest["model_sha256"] != file_hash(weight_file):
        raise ValueError("Patch model fingerprint mismatch")
    model = PatchEncoder(len(manifest["patterns"]))
    model.load_state_dict(torch.load(weight_file, map_location="cpu", weights_only=True))
    return model.eval(), manifest
