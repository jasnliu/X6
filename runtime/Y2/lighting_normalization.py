"""Reference-free local contrast plus legacy reference-matching comparison.

LocalContrastProcessor is the live default. LightingNormalizer retains the old
training-reference method for reproducible comparisons. Neither changes geometry.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

QUANTILES = [15, 30, 50, 70, 85]


class LocalContrastProcessor:
    """Reference-free, deterministic luminance-only CLAHE, with bounded change.

    No resizing, reference selection, global exposure fit, or temporal state.
    Local histograms remain content-dependent; this is not lighting invariance.
    """

    def __init__(self, clip_limit=1.5, strength=.5, max_delta=16):
        if (not np.isfinite([clip_limit, strength, max_delta]).all() or
                clip_limit <= 0 or not 0 <= strength <= 1 or not 0 <= max_delta <= 255):
            raise ValueError('Invalid local contrast parameters')
        self.strength = strength
        self.max_delta = max_delta
        self._clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))

    def reset(self):
        pass  # Identical inputs always produce identical outputs.

    def apply(self, frame):
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3 or not frame.size:
            raise ValueError('Expected a nonempty 8-bit BGR image')
        yuv = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        luminance = yuv[:, :, 0]
        enhanced = self._clahe.apply(luminance)
        delta = np.rint(np.clip((enhanced.astype(np.float32)-luminance) * self.strength,
                               -self.max_delta, self.max_delta)).astype(np.int16)
        # Apply the same additive luminance adjustment to B,G,R. This preserves
        # channel differences exactly except where the output clips at 0/255.
        # Avoid a full color-space round trip introducing its own color errors.
        return cv2.add(frame, cv2.merge([delta, delta, delta]), dtype=cv2.CV_8U)


def make_processor(mode='local', profile_path=None):
    if mode == 'none':
        return None
    if mode == 'local':
        return LocalContrastProcessor()
    if mode == 'reference':
        if profile_path is None:
            raise ValueError('Reference mode requires a lighting profile')
        return LightingNormalizer.load(profile_path)
    raise ValueError(f'Unknown preprocessing mode: {mode}')


def image_statistics(frame):
    height, width = frame.shape[:2]
    sample = cv2.resize(frame, (max(1, round(width * min(1, 160 / width))),
                                max(1, round(height * min(1, 160 / width)))),
                        interpolation=cv2.INTER_AREA)
    return np.percentile(sample.reshape(-1, 3), QUANTILES, axis=0)


def build_profile(directory: Path):
    paths = sorted(p for p in directory.iterdir() if p.suffix.lower() in
                   {'.png', '.jpg', '.jpeg', '.bmp'})
    if not paths:
        raise ValueError(f'No training images in {directory}')
    stats = []
    for path in paths:
        frame = cv2.imread(str(path))
        if frame is None:
            raise ValueError(f'Cannot read training image: {path}')
        stats.append(image_statistics(frame))
    return {'version': 1, 'quantiles': QUANTILES, 'image_count': len(paths),
            'target_bgr': np.median(stats, axis=0).tolist(),
            'references_bgr': np.asarray(stats).tolist(), 'strength': 1.0}


class LightingNormalizer:
    def __init__(self, profile, smoothing=0.2):
        self.target = np.asarray(profile['target_bgr'], dtype=float)
        self.strength = float(profile.get('strength', 1.0))
        if (profile.get('version') != 1 or profile.get('quantiles') != QUANTILES
                or self.target.shape != (5, 3) or not np.isfinite(self.target).all()
                or np.any(self.target < 0) or np.any(self.target > 255)
                or np.any(np.diff(self.target, axis=0) < 0)
                or not 0 <= self.strength <= 1 or not 0 < smoothing <= 1):
            raise ValueError('Invalid lighting normalization profile')
        self.references = np.asarray(profile.get('references_bgr', [self.target]), dtype=float)
        if (self.references.ndim != 3 or self.references.shape[1:] != (5, 3)
                or len(self.references) == 0 or not np.isfinite(self.references).all()
                or np.any(self.references < 0) or np.any(self.references > 255)
                or np.any(np.diff(self.references, axis=1) < 0)):
            raise ValueError('Invalid lighting reference bank')
        self.smoothing = smoothing
        self._parameters = None

    @classmethod
    def load(cls, path):
        return cls(json.loads(Path(path).read_text()))

    def reset(self):
        self._parameters = None

    def apply(self, frame):
        if frame.dtype != np.uint8 or frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError('Expected an 8-bit BGR image')
        source = image_statistics(frame)
        # Match distribution shape against each training scene, allowing only a
        # bounded gain/gamma change. This avoids forcing every scene to one mean.
        candidates = np.zeros((len(self.references), 2, 3), dtype=float)
        candidates[:, 0] = 1
        scores = np.zeros(len(self.references))
        for channel in range(3):
            valid = (source[:, channel] > 4) & (source[:, channel] < 250)
            if valid.sum() < 3 or np.ptp(source[valid, channel]) < 8:
                continue
            x = np.log(source[valid, channel] / 255)
            y = np.log(np.maximum(self.references[:, valid, channel], 1) / 255)
            centered = x - x.mean()
            gamma = np.clip(np.sum((y - y.mean(axis=1, keepdims=True)) * centered,
                                   axis=1) / np.sum(centered ** 2), .45, 2.2)
            log_gain = np.clip(np.median(y - gamma[:, None] * x, axis=1),
                               np.log(.4), np.log(4))
            residual = y - gamma[:, None] * x - log_gain[:, None]
            scores += np.mean(residual ** 2, axis=1)
            # Prefer a smaller correction when two references explain the image.
            scores += .0002 * ((gamma - 1) ** 2 + log_gain ** 2)
            candidates[:, 0, channel] = 1 + self.strength * (gamma - 1)
            candidates[:, 1, channel] = self.strength * log_gain
        parameters = candidates[np.argmin(scores)]
        if self._parameters is None:
            self._parameters = parameters
        else:
            self._parameters += self.smoothing * (parameters - self._parameters)
        levels = np.arange(256, dtype=float)[:, None] / 255
        lut = np.rint(np.clip(255 * np.exp(self._parameters[1]) *
                              levels ** self._parameters[0], 0, 255)).astype(np.uint8)
        return cv2.LUT(frame, lut.reshape(256, 1, 3))
