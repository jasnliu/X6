"""One bounded perception worker; both windows receive one immutable packet."""
from dataclasses import dataclass
import json
from pathlib import Path
import threading
import time
import traceback

import numpy as np

from .capture import FramePair, validate_metadata
from .config import Y2, sibling_paths
from .disc import FlatDisc, estimate_disc
from .geometry import AboveMarker, above_target, locate_target
from .segmentation import CymbalHighlight, highlight_cymbal
from .surface import build_surface
from .tracking import RideTracker


class Replay:
    """Saved inputs only. Never creates an SDK context or opens a device."""
    def __init__(self, path, cal):
        with np.load(path, allow_pickle=False) as data:
            self.meta = json.loads(str(data['meta']))
            self.header = json.loads(str(data['header']))
            self.color, self.depth = data['color'].copy(), data['depth'].copy()
            if 'calibration' in data and json.loads(str(data['calibration'])) != cal:
                raise ValueError('Saved pair uses a different X5 calibration; pass --calibration with its saved calibration.json')
        validate_metadata(self.meta, cal)
        if self.color.shape != (720, 1280, 3) or self.color.dtype != np.uint8 or self.depth.shape != (800, 1280) or self.depth.dtype != np.uint16:
            raise ValueError('Invalid saved RGB/depth geometry or encoding')
        self.error = None
        self.count = self.skipped_sync = self.corrupt_frames = 0
        self.stopped = False
        self.last_at = 0.
        self.latest = None

    def start(self):
        pass

    def snapshot(self):
        now = time.monotonic()
        if not self.stopped and now-self.last_at >= .1:
            self.count += 1
            self.last_at = now
            header = dict(self.header, received=now, sequence=self.count, replay=True)
            self.latest = FramePair(header, self.color, self.depth)
        return self.latest

    def close(self):
        self.stopped = True


@dataclass(frozen=True)
class Packet:
    pair: FramePair
    image: np.ndarray
    detections: list
    track: object
    target: object
    mesh: object
    inference_s: float
    processing_s: float
    completed: float
    above: AboveMarker | None = None
    highlight: CymbalHighlight | None = None
    disc: FlatDisc | None = None


class Perception:
    def __init__(self, source, calibration, *, model=None, smoothing=.35, mesh_step=4):
        self.source, self.calibration = source, calibration
        self.model_path = Path(model or Y2/'models/snare.pt')
        self.mesh_step = mesh_step
        self.tracker = RideTracker(smoothing)
        self.stop_event = threading.Event()
        self.frozen = threading.Event()
        self.reset_event = threading.Event()
        self.lock = threading.Lock()
        self.latest = self.error = None
        self.status = 'Loading Y2 model…'
        self.thread = threading.Thread(target=self._run, name='dt1-perception', daemon=True)

    def start(self):
        self.thread.start()

    def snapshot(self):
        with self.lock:
            return self.latest

    def _run(self):
        try:
            sibling_paths()
            import torch
            import cv2
            import realtime_detector as detector
            from lighting_normalization import make_processor
            torch.set_num_threads(2)
            cv2.setNumThreads(2)
            model = detector.load_model(self.model_path)
            names = model.names
            if names.get(0) != 'cymbal':
                raise ValueError('Expected Y2 model with class 0 = cymbal')
            inference = detector.InferenceWorker(model, 640, .5, 'cpu')
            normalizer = make_processor('local')
            # Warm up before using live observations; black image isn't a measurement.
            model.predict(np.zeros((720, 1280, 3), np.uint8), imgsz=640, conf=.5, device='cpu', verbose=False)
            self.status = 'Waiting for paired camera frames…'
            last_sequence = None
            while not self.stop_event.is_set():
                if self.frozen.is_set():
                    self.stop_event.wait(.04)
                    continue
                if self.reset_event.is_set():
                    self.tracker.reset()
                    self.reset_event.clear()
                pair = self.source.snapshot()
                if pair is None or pair.header['sequence'] == last_sequence:
                    self.stop_event.wait(.01)
                    continue
                last_sequence = pair.header['sequence']
                if time.monotonic()-pair.header['received'] > .5:
                    continue
                started = time.monotonic()
                processed = normalizer.apply(pair.color)
                detections, elapsed = inference.infer(processed)
                track = self.tracker.update(detections, pair.header['received'])
                target = locate_target(pair.depth, pair.header['scale_m'], self.source.meta,
                                       self.calibration['T_base_depth'], track.pixel, track.box, detections)
                mesh = build_surface(pair.depth, pair.header['scale_m'], self.source.meta,
                                     self.calibration['T_base_depth'], step=self.mesh_step)
                highlight = highlight_cymbal(pair.depth, pair.header['scale_m'], self.source.meta,
                                             target, mesh)
                disc = estimate_disc(pair.depth, pair.header['scale_m'], self.source.meta,
                                     self.calibration['T_base_depth'], highlight)
                above = above_target(target, self.source.meta, self.calibration['T_base_depth'], disc)
                packet = Packet(pair, detector.draw_detections(processed, detections), detections, track,
                                target, mesh, elapsed, time.monotonic()-started, time.monotonic(), above, highlight, disc)
                with self.lock:
                    self.latest = packet
                self.status = 'Running'
        except Exception as exc:
            self.error = str(exc)
            traceback.print_exc()

    def close(self):
        self.stop_event.set()
        if self.thread.is_alive():
            self.thread.join(timeout=8)
