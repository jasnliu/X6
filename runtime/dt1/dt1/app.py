"""DT1 entry point: paired RGB and X5-world depth preview, never robot control."""
import argparse
from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path
import signal
import sys
import time

import cv2
import numpy as np

from .capture import Camera
from .config import ROOT, load_calibration
from .geometry import ABOVE_TARGET_M
from .pipeline import Perception, Replay
from .tracking import target_pixel


def target_dict(target):
    return dict(pixel=None if target.pixel is None else target.pixel.tolist(),
                world_m=None if target.world is None else target.world.tolist(),
                depth_camera_m=None if target.depth_point is None else target.depth_point.tolist(),
                status=target.status, support=target.support, local_mad_mm=target.spread_mm,
                reprojection_px=target.reprojection_px)


def above_dict(marker):
    return dict(world_m=None if marker is None else marker.world.tolist(),
                pixel=None if marker is None or marker.pixel is None else marker.pixel.tolist(),
                offset_world_m=None if marker is None else marker.offset_world.tolist(),
                distance_m=ABOVE_TARGET_M, direction='estimated_disc_upward_normal',
                origin='measured_red_target', inferred=True, measured_surface=False)


def summary(rows):
    valid = [r for r in rows if r['target']['world_m'] is not None]
    result = dict(processed_frames=len(rows), valid_targets=len(valid),
                  valid_fraction=len(valid)/len(rows) if rows else 0)
    for key in ('latency_ms', 'pair_skew_ms', 'processing_ms', 'inference_ms'):
        values = [r[key] for r in rows]
        result[key] = dict(median=float(np.median(values)), maximum=float(np.max(values))) if values else None
    stable = valid[5:] if len(valid) > 5 else valid
    for key, scale, name in (('world_m', 1000, 'world_std_mm'), ('pixel', 1, 'smoothed_pixel_std')):
        result[name] = (np.std([r['target'][key] for r in stable], axis=0)*scale).tolist() if stable else None
    raw = [r['raw_pixel'] for r in rows[5:] if r['raw_pixel'] is not None]
    result['raw_pixel_std'] = np.std(raw, axis=0).tolist() if raw else None
    return result


class Application:
    def __init__(self, qt, args, cal, cal_path, cal_hash):
        from .view import RGBWindow, DepthWindow, QtCore, QtGui, QtWidgets
        self.QtCore = QtCore
        self.qt, self.args, self.cal = qt, args, cal
        self.cal_path, self.cal_hash = cal_path, cal_hash
        self.folder = args.output.resolve()
        self.folder.mkdir(parents=True, exist_ok=True)
        self.closing = False
        self.frozen = False
        self.packet = None
        self.last_sequence = None
        self.minimum_received = 0.
        self.rows = deque(maxlen=600)
        self.errors = []
        self.ui_checks = []
        self.ui_started = False
        self.stale = False
        self.started = time.monotonic()
        self.rgb = RGBWindow(self.close)
        self.depth = DepthWindow(self.close, cal)
        mode = 'SAVED REPLAY' if args.replay else 'LIVE CAMERA'
        self.rgb.banner.setText(f'{mode} · rightmost cymbal · smoothed (1,1) · no robot connection')
        self.depth.banner.setText('Blue: measured ride · red: target · green dot: +3 in along disc normal')
        self.rgb.freeze.clicked.connect(self.toggle_freeze)
        self.rgb.reset.clicked.connect(self.reset)
        self.rgb.save.clicked.connect(self.save)
        self.rgb.retry.clicked.connect(self.retry)
        self.rgb.retry.setEnabled(not bool(args.replay))
        self.shortcuts = []
        for window in (self.rgb, self.depth):
            for key, callback in [('Space', self.toggle_freeze), ('R', self.reset), ('S', self.save),
                                  ('F', self.depth.fit), ('T', self.depth.focus_target),
                                  ('D', self.depth.disc_button.click), ('Escape', self.close)]:
                shortcut = QtWidgets.QShortcut(QtGui.QKeySequence(key), window)
                shortcut.activated.connect(callback)
                self.shortcuts.append(shortcut)
        screen = qt.primaryScreen().availableGeometry()
        width = max(520, min(920, (screen.width()-30)//2))
        height = min(680, screen.height()-50)
        self.rgb.setGeometry(screen.x()+5, screen.y()+20, width, height)
        self.depth.setGeometry(screen.x()+width+15, screen.y()+20, width, height)
        self.rgb.show()
        self.depth.show()
        self.start_source()
        self.timer = QtCore.QTimer()
        self.timer.timeout.connect(self.tick)
        self.timer.start(40)
        if args.seconds:
            QtCore.QTimer.singleShot(round(args.seconds*1000), self.close)
        qt.aboutToQuit.connect(self.cleanup)

    def start_source(self):
        self.source = (Replay(self.args.replay, self.cal) if self.args.replay else
                       Camera(self.cal, self.folder, color_fps=self.args.color_fps,
                              encoding=self.args.encoding, max_skew_ms=self.args.max_skew_ms))
        self.worker = Perception(self.source, self.cal, model=self.args.model,
                                 smoothing=self.args.smoothing, mesh_step=self.args.mesh_step)
        self.source.start()
        self.worker.start()

    def message(self, text):
        self.rgb.status.setText(text)
        self.depth.status.setText(text)

    def tick(self):
        if self.closing:
            return
        error = self.source.error or self.worker.error
        if error:
            if not self.errors or self.errors[-1] != error:
                self.errors.append(error)
                print('DT1 error:', error, flush=True)
            self.message(('FROZEN snapshot · ' if self.frozen else '')+'Error: '+error+' · Retry camera or close.')
            if not self.frozen:
                self.depth.hide_target()
                if self.packet is not None:
                    self.rgb.display(self.packet, stale=True)
            return
        if self.frozen:
            return
        packet = self.worker.snapshot()
        now = time.monotonic()
        if packet is None or packet.pair.header['received'] < self.minimum_received:
            self.message(self.worker.status)
            return
        age = now-packet.pair.header['received']
        if age > 1.0:
            self.message(f'Stale RGB/depth pair ({age:.1f} s old) · waiting for fresh paired data; target unavailable')
            if not self.stale:
                self.rgb.display(packet, stale=True)
                self.depth.hide_target()
                self.stale = True
            return
        if packet.pair.header['sequence'] == self.last_sequence:
            return
        self.stale = False
        self.packet = packet
        self.last_sequence = packet.pair.header['sequence']
        self.rgb.display(packet)
        self.depth.display(packet)
        self.status_text()
        header = packet.pair.header
        row = dict(sequence=header['sequence'], captured=header['received'],
                   latency_ms=age*1000, inference_ms=packet.inference_s*1000, processing_ms=packet.processing_s*1000,
                   pair_skew_ms=abs(header['depth_timestamp_us']-header['color_timestamp_us'])/1000,
                   raw_pixel=None if packet.track.raw_box is None else target_pixel(packet.track.raw_box).tolist(),
                   target=target_dict(packet.target), above_target=above_dict(packet.above),
                   cymbal_highlight=packet.highlight.summary(), flat_disc=packet.disc.summary())
        self.rows.append(row)
        if len(self.rows) == 1 or len(self.rows) % 30 == 0:
            print(f"Pair {self.last_sequence} · {packet.target.status} · {age*1000:.0f} ms latency", flush=True)
        if self.args.ui_check:
            self.exercise_ui()

    def status_text(self):
        if self.packet is None:
            return
        p = self.packet
        header = p.pair.header
        prefix = 'FROZEN snapshot' if self.frozen else ('SAVED REPLAY' if self.args.replay else 'LIVE')
        skew = abs(header['depth_timestamp_us']-header['color_timestamp_us'])/1000
        self.rgb.status.setText(f'{prefix} · pair {header["sequence"]} · RGB/depth difference {skew:.1f} ms\n'
                               f'{p.track.status} · {p.target.status}\n'
                               f'Processing {p.processing_s*1000:.0f} ms · smoothing τ={self.args.smoothing:.2f} s')
        target = p.target
        xyz = ('No valid 3D target — both markers hidden' if target.world is None else
               'World X / Y / Z: '+' / '.join(f'{v:+.4f}' for v in target.world)+' m')
        quality = ('' if target.world is None else
                   f' · support {target.support} · local MAD {target.spread_mm:.1f} mm')
        self.depth.status.setText(f'{prefix} · pair {header["sequence"]} · {xyz}\n'
                                 f'{p.highlight.status} · {target.status}{quality}\n'
                                 'X5 calibration loaded; physical depth/world accuracy is not certified.')

    def toggle_freeze(self):
        if self.packet is None or self.closing:
            return
        self.frozen = not self.frozen
        if self.frozen:
            self.worker.frozen.set()
        else:
            self.minimum_received = time.monotonic()
            self.worker.reset_event.set()
            self.worker.frozen.clear()
        self.rgb.freeze.setText('Resume both [Space]' if self.frozen else 'Freeze both [Space]')
        self.rgb.reset.setEnabled(not self.frozen)
        self.status_text()

    def reset(self):
        if self.frozen or self.closing:
            return
        self.minimum_received = time.monotonic()
        self.worker.reset_event.set()
        self.depth.hide_target()
        if self.packet is not None:
            self.rgb.display(self.packet, stale=True)
        self.message('Resetting ride selection and smoothing; waiting for a new pair…')

    def retry(self):
        if self.args.replay or self.closing:
            return
        self.source.close()
        self.worker.close()
        self.packet = None
        self.last_sequence = None
        self.frozen = False
        self.minimum_received = time.monotonic()
        self.rgb.freeze.setText('Freeze both [Space]')
        self.rgb.reset.setEnabled(True)
        self.depth.hide_target()
        self.rgb.image.source = None
        self.rgb.image.setText('Reconnecting camera…')
        self.start_source()

    def save(self):
        if self.packet is None:
            self.message('No paired result to save yet.')
            return
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
        folder = self.folder/'snapshots'/stamp
        folder.mkdir(parents=True)
        p = self.packet
        np.savez_compressed(folder/'pair.npz', color=p.pair.color, depth=p.pair.depth,
                            header=json.dumps(p.pair.header), meta=json.dumps(self.source.meta), calibration=json.dumps(self.cal))
        (folder/'calibration.json').write_text(json.dumps(self.cal, indent=2)+'\n')
        info = dict(calibration_path=str(self.cal_path), calibration_sha256=self.cal_hash,
                    model_path=str(self.worker.model_path), mode='replay' if self.args.replay else 'live',
                    frozen=self.frozen, detections=p.detections, target=target_dict(p.target),
                    above_target=above_dict(p.above), cymbal_highlight=p.highlight.summary(),
                    flat_disc=p.disc.summary(), flat_disc_requested=self.depth.disc_button.isChecked(),
                    flat_disc_visible=bool(self.depth.flat_disc.actor.GetVisibility()))
        (folder/'target.json').write_text(json.dumps(info, indent=2)+'\n')
        self.rgb.grab().save(str(folder/'rgb_window.png'))
        self.depth.screenshot(folder/'depth_surface.png')
        print('Saved paired RGB/depth and target:', folder, flush=True)
        self.rgb.status.setText('Saved '+str(folder))

    def exercise_ui(self):
        if self.ui_started or self.packet.target.world is None:
            return
        self.ui_started = True
        windows = [w for w in self.qt.topLevelWidgets() if w.isVisible() and w in (self.rgb, self.depth)]
        self.ui_checks.append(dict(check='two_visible_windows', passed=len(windows) == 2))
        above = self.packet.above
        good = (above is not None and self.packet.disc.valid and self.depth.above_marker.GetVisibility()
                and np.allclose(above.world-self.packet.target.world, ABOVE_TARGET_M*self.packet.disc.normal, atol=1e-12, rtol=0)
                and np.isclose(np.linalg.norm(above.world-self.packet.target.world), ABOVE_TARGET_M, atol=1e-12, rtol=0)
                and np.allclose(self.depth.above_sphere.GetCenter(), above.world, atol=1e-12, rtol=0))
        self.ui_checks.append(dict(check='green_marker_three_inches_along_current_disc_normal', passed=bool(good)))
        good = (np.any(self.packet.highlight.face_mask)
                and self.depth.surface.mapper.GetScalarVisibility())
        self.ui_checks.append(dict(check='blue_connected_surface_visible', passed=bool(good)))
        self.rgb.grab().save(str(self.folder/'rgb_window.png'))
        self.depth.screenshot(self.folder/'depth_surface.png')
        self.qt.primaryScreen().grabWindow(int(self.depth.winId())).save(str(self.folder/'depth_window.png'))
        self.ui_checks.append(dict(check='flat_disc_hidden_by_default', passed=not bool(self.depth.flat_disc.actor.GetVisibility())))
        self.depth.disc_button.click()
        self.ui_checks.append(dict(check='show_flat_disc', passed=bool(self.depth.flat_disc.actor.GetVisibility())))
        self.depth.screenshot(self.folder/'flat_disc.png')
        self.depth.disc_button.click()
        self.ui_checks.append(dict(check='hide_flat_disc', passed=not bool(self.depth.flat_disc.actor.GetVisibility())))
        good = (above is not None and bool(self.depth.above_marker.GetVisibility())
                and np.allclose(self.depth.above_sphere.GetCenter(), above.world, atol=1e-12, rtol=0))
        self.ui_checks.append(dict(check='green_normal_offset_independent_of_disc_visibility', passed=bool(good)))
        self.depth.disc_button.click()
        sequence = self.last_sequence
        target = self.packet.target.world.copy()
        above_world = above.world.copy() if above is not None else None
        highlight_mask = self.packet.highlight.face_mask.copy()
        frozen_disc = self.packet.disc
        self.rgb.freeze.click()

        def check_frozen():
            if self.closing:
                return
            good = self.frozen and self.last_sequence == sequence and np.array_equal(self.packet.target.world, target)
            self.ui_checks.append(dict(check='freeze_both_same_pair_and_target', passed=bool(good)))
            good = (self.packet.above is not None and above_world is not None
                    and np.array_equal(self.packet.above.world, above_world)
                    and self.depth.above_marker.GetVisibility())
            self.ui_checks.append(dict(check='freeze_green_marker_same_pair', passed=bool(good)))
            good = np.array_equal(self.packet.highlight.face_mask, highlight_mask)
            self.ui_checks.append(dict(check='freeze_blue_surface_same_pair', passed=bool(good)))
            good = self.packet.disc is frozen_disc and bool(self.depth.flat_disc.actor.GetVisibility())
            self.ui_checks.append(dict(check='freeze_flat_disc_same_pair', passed=good))
            self.qt.primaryScreen().grabWindow(int(self.depth.winId())).save(str(self.folder/'flat_disc_window.png'))
            self.rgb.freeze.click()
            self.QtCore.QTimer.singleShot(1600, check_resumed)

        def check_resumed():
            if self.closing:
                return
            good = not self.frozen and self.last_sequence != sequence
            self.ui_checks.append(dict(check='resume_new_pair', passed=bool(good)))
            good = (self.packet.disc is not frozen_disc and self.depth.last_packet.disc is self.packet.disc
                    and bool(self.depth.flat_disc.actor.GetVisibility()))
            self.ui_checks.append(dict(check='flat_disc_updates_with_new_pair', passed=good))
            good = (self.packet.above is not None and self.packet.disc.valid
                    and np.allclose(self.packet.above.world-self.packet.target.world,
                                    ABOVE_TARGET_M*self.packet.disc.normal, atol=1e-12, rtol=0))
            self.ui_checks.append(dict(check='green_uses_updated_pair_disc_normal', passed=bool(good)))
            self.rgb.reset.click()
            good = not self.depth.marker.GetVisibility() and not self.depth.above_marker.GetVisibility()
            self.ui_checks.append(dict(check='reset_hides_both_3d_markers', passed=bool(good)))
            good = not self.depth.surface.mapper.GetScalarVisibility()
            self.ui_checks.append(dict(check='reset_clears_blue_surface', passed=bool(good)))
            self.depth.disc_button.click()
            self.depth.disc_button.click()
            good = not bool(self.depth.flat_disc.actor.GetVisibility())
            self.ui_checks.append(dict(check='reset_hides_disc_and_toggle_cannot_restore_stale_fit', passed=good))
            self.depth.fit_button.click()
            self.depth.target_button.click()
            self.QtCore.QTimer.singleShot(1600, check_reset)

        def check_reset():
            if self.closing:
                return
            self.ui_checks.append(dict(check='reset_reacquires_target', passed=self.packet.target.world is not None))
            self.ui_checks.append(dict(check='reset_reacquires_flat_disc', passed=bool(self.depth.flat_disc.actor.GetVisibility())))
            self.depth.target_button.click()
            self.depth.screenshot(self.folder/'depth_focused.png')
            self.depth.fit_button.click()
            self.qt.primaryScreen().grabWindow(int(self.depth.winId())).save(str(self.folder/'depth_window.png'))
            self.rgb.save.click()
            self.ui_checks.append(dict(check='save_pair', passed=bool(list((self.folder/'snapshots').glob('*/pair.npz')))))
            print('Native UI checks:', json.dumps(self.ui_checks), flush=True)

        self.QtCore.QTimer.singleShot(600, check_frozen)

    def report(self):
        rows = list(self.rows)
        report = dict(mode='saved_replay' if self.args.replay else 'live_camera',
                      elapsed_s=time.monotonic()-self.started, calibration_path=str(self.cal_path),
                      calibration_sha256=self.cal_hash, calibration_depth_mapping_verified=self.cal.get('depth_mapping_verified', False),
                      camera_frames=self.source.count, skipped_sync=self.source.skipped_sync, corrupt_rgb=self.source.corrupt_frames,
                      errors=self.errors, renderer_errors=self.depth.errors, ui_checks=self.ui_checks,
                      flat_disc_requested=self.depth.disc_button.isChecked(),
                      metrics=summary(rows), samples=rows,
                      motor_access=False, warning='Reprojection is an internal consistency check, not independent physical accuracy validation.')
        (self.folder/'report.json').write_text(json.dumps(report, indent=2)+'\n')
        print('Report:', self.folder/'report.json', flush=True)

    def cleanup(self):
        if getattr(self, 'cleaned', False):
            return
        self.cleaned = True
        self.worker.stop_event.set()
        self.source.close()
        self.worker.close()
        self.report()
        self.depth.widget.Finalize()

    def close(self):
        if self.closing:
            return
        self.closing = True
        self.timer.stop()
        self.qt.quit()


def parser():
    p = argparse.ArgumentParser(description='Two-window camera-only ride RGB-to-depth target preview using X5 calibration.')
    p.add_argument('--calibration', type=Path, help='default: current X5 DEFAULT_CALIBRATION, validated by X5')
    p.add_argument('--model', type=Path, help='default: ../Y2/models/snare.pt')
    p.add_argument('--replay', type=Path, help='saved DT1 pair.npz; does not open camera')
    p.add_argument('--output', type=Path, default=ROOT/'artifacts/latest')
    p.add_argument('--smoothing', type=float, default=.35, help='box EMA time constant in seconds; default .35')
    p.add_argument('--mesh-step', type=int, choices=(2, 4, 6, 8), default=4, help='display only; target always full-resolution')
    p.add_argument('--color-fps', type=int, choices=(10, 15, 30), default=30)
    p.add_argument('--encoding', choices=('mjpeg', 'yuyv'), default='mjpeg')
    p.add_argument('--max-skew-ms', type=float, default=40, help='maximum RGB/depth device timestamp difference')
    p.add_argument('--seconds', type=float, default=0, help='optional timed camera-only UI check and clean exit')
    p.add_argument('--ui-check', action='store_true', help='exercise actual Freeze/Resume/Reset/Save controls and take screenshots')
    return p


def main():
    p = parser()
    args = p.parse_args()
    if not np.isfinite([args.seconds, args.smoothing, args.max_skew_ms]).all() or args.seconds < 0 or args.smoothing <= 0 or not 0 < args.max_skew_ms <= 100:
        p.error('Require seconds >= 0, smoothing > 0 and 0 < max-skew-ms <= 100')
    cal, path, digest = load_calibration(args.calibration)
    print('X5 calibration:', path, flush=True)
    print('Camera only. No CAN, serial, encoder queries or motor control.', flush=True)
    from .view import QtWidgets
    qt = QtWidgets.QApplication(sys.argv[:1])
    app = Application(qt, args, cal, path, digest)
    signal.signal(signal.SIGINT, lambda *_: app.close())
    signal.signal(signal.SIGTERM, lambda *_: app.close())
    try:
        qt.exec_()
    finally:
        app.cleanup()
    if not app.rows or app.errors or app.depth.errors or (args.ui_check and (len(app.ui_checks) < 5 or not all(c['passed'] for c in app.ui_checks))):
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
