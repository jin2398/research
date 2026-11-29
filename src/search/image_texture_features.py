"""Extract local contrast, directional repetition and frequency evidence."""

from __future__ import annotations

import numpy as np
from PIL import Image

SIZE = 112
AXIS = np.linspace(-1, 1, SIZE, dtype="float32")
CENTER = np.exp(-2.2 * (AXIS[:, None]**2 + AXIS[None, :]**2))
WINDOW = np.outer(np.hanning(SIZE), np.hanning(SIZE))
FY = np.fft.fftfreq(SIZE)[:, None]
FX = np.fft.rfftfreq(SIZE)[None, :]
RADIUS = np.sqrt(FY**2 + FX**2)
DIRECTION = np.abs(np.arctan2(FY, FX))
BANDS = tuple((RADIUS >= a) & (RADIUS < b) for a, b in
              ((.025, .055), (.055, .10), (.10, .17), (.17, .28), (.28, .45), (.45, .75)))
ANGLE = tuple((DIRECTION >= a) & (DIRECTION < b) & (RADIUS >= .045) for a, b in
              ((0., np.pi/8), (np.pi/8, 3*np.pi/8), (3*np.pi/8, 5*np.pi/8), (5*np.pi/8, np.pi)))


def _average(values, weights):
    return np.sum(values * weights) / max(float(weights.sum()), 1e-7)


def describe_texture(photo: Image.Image) -> np.ndarray:
    with photo.resize((SIZE, SIZE), Image.Resampling.BILINEAR) as small:
        with small.convert("RGB") as rgb:
            pixels = np.asarray(rgb, dtype="float32") / 255
    corner = np.concatenate([pixels[y:y+7, x:x+7].reshape(-1, 3)
                             for y in (0, SIZE-7) for x in (0, SIZE-7)])
    background = np.median(corner, axis=0)
    contrast = np.max(np.abs(pixels - background), axis=-1)
    weights = CENTER * (.16 + .84 * np.clip(contrast / .22, 0, 1))
    gray = .299*pixels[:, :, 0] + .587*pixels[:, :, 1] + .114*pixels[:, :, 2]
    saturation = np.ptp(pixels, axis=2)
    features = []
    for signal in (gray, saturation):
        for shift in (1, 2, 4, 8):
            dx = np.abs(signal[:, shift:] - signal[:, :-shift])
            dy = np.abs(signal[shift:, :] - signal[:-shift, :])
            wx = np.minimum(weights[:, shift:], weights[:, :-shift])
            wy = np.minimum(weights[shift:, :], weights[:-shift, :])
            for difference, attention in ((dx, wx), (dy, wy)):
                features.extend((_average(difference, attention),
                                 _average(difference**2, attention),
                                 _average(difference > .08, attention)))
        # A local high-pass residual makes fabric edges and print repeats
        # more visible than broad lighting or a single silhouette boundary.
        core = signal[1:-1, 1:-1]
        residual = core - (signal[1:-1, :-2] + signal[1:-1, 2:]
                           + signal[:-2, 1:-1] + signal[2:, 1:-1]) * .25
        center = weights[1:-1, 1:-1]
        features.extend((_average(np.abs(residual), center),
                         _average(residual**2, center)))
        for lag in (2, 4, 8, 12, 16):
            features.extend((_average(residual[:, lag:] * residual[:, :-lag],
                                      center[:, lag:] * center[:, :-lag]),
                             _average(residual[lag:, :] * residual[:-lag, :],
                                      center[lag:, :] * center[:-lag, :])))
        spatial = (signal - _average(signal, weights)) * weights * WINDOW
        power = np.abs(np.fft.rfft2(spatial))**2
        power[RADIUS < .025] = 0
        total = max(1e-8, power.sum())
        features.extend(np.sqrt(power[band].sum()/total) for band in (*BANDS, *ANGLE))
    return np.asarray(features, dtype="float32")
