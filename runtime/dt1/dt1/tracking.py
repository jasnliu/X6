"""Rightmost cymbal selection and time-based robust bounding-box smoothing."""
from collections import deque
from dataclasses import dataclass
import math

import numpy as np


def box_of(detection):
    try:
        box = np.asarray(detection['box'], dtype=float)
        if box.shape == (4,) and np.isfinite(box).all() and np.all(box[2:] > box[:2]):
            return box
    except (KeyError, TypeError, ValueError):
        pass
    return None


def rightmost(detections):
    candidates = [d for d in detections if d.get('class_id') == 0 and box_of(d) is not None]
    return max(candidates, key=lambda d: (box_of(d)[0]+box_of(d)[2], d.get('confidence', 0))) if candidates else None


def target_pixel(box):
    left, top, right, bottom = box
    return np.array([left+(right-left)/3., bottom-(bottom-top)/3.])


def iou(a, b):
    size = np.maximum(0, np.minimum(a[2:], b[2:])-np.maximum(a[:2], b[:2]))
    overlap = np.prod(size)
    return overlap/(np.prod(a[2:]-a[:2])+np.prod(b[2:]-b[:2])-overlap)


@dataclass(frozen=True)
class Track:
    box: np.ndarray | None
    raw_box: np.ndarray | None
    status: str

    @property
    def pixel(self):
        return None if self.box is None else target_pixel(self.box)


class RideTracker:
    def __init__(self, tau=.35):
        if not math.isfinite(tau) or tau <= 0:
            raise ValueError('Smoothing time must be positive')
        self.tau = tau
        self.reset()

    def reset(self):
        self.box = None
        self.last_time = self.last_seen = None
        self.history = deque(maxlen=3)
        self.pending = None
        self.pending_count = 0

    def update(self, detections, now):
        if self.last_time is not None and now <= self.last_time:
            return Track(None, None, 'Repeated/out-of-order observation')
        chosen = rightmost(detections)
        if chosen is None:
            return Track(None, None, 'Ride not detected')
        raw = box_of(chosen)
        count = sum(d.get('class_id') == 0 and box_of(d) is not None for d in detections)
        if self.box is not None:
            # A lone, unrelated left cymbal must not replace a temporarily lost ride.
            if count == 1 and iou(raw, self.box) < .15:
                return Track(None, raw, 'Ride lost; unrelated cymbal ignored (Reset to reselect)')
            size = np.maximum(self.box[2:]-self.box[:2], 1)
            jump = np.max(np.abs(raw-self.box)/np.tile(size, 2)) > .25
            if jump:
                if self.pending is not None and iou(raw, self.pending) > .6:
                    self.pending_count += 1
                else:
                    self.pending_count = 1
                self.pending = raw.copy()
                if self.pending_count < 3:
                    return Track(None, raw, 'Rejecting box jump; confirming new position')
                self.box = None
                self.history.clear()
            self.pending = None
            self.pending_count = 0
        if self.last_seen is not None and now-self.last_seen > .75:
            self.history.clear()
            self.box = None
        self.history.append(raw.copy())
        robust = np.median(np.stack(self.history), axis=0)
        if self.box is None:
            self.box = robust
        else:
            alpha = 1-math.exp(-(now-self.last_time)/self.tau)
            self.box = self.box+alpha*(robust-self.box)
        self.last_time = self.last_seen = now
        return Track(self.box.copy(), raw.copy(), 'Tracking rightmost cymbal')
