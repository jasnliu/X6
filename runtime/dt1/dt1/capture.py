"""Single-owner camera bridge with a bounded, latest-only paired-frame mailbox."""
import argparse
import ctypes
import fcntl
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import subprocess
import threading
import time

import cv2
import numpy as np

from .config import ROOT, SDK, load_calibration


def build():
    folder = ROOT / 'build'
    folder.mkdir(exist_ok=True)
    jobs = [
        ('rgbd_capture', ROOT/'cpp/rgbd_capture.cpp', ['g++', '-std=c++17', '-O2', '-Wall', '-Wextra'],
         ['-I'+str(SDK/'include'), '-L'+str(SDK/'lib'), '-Wl,-rpath,'+str(SDK/'lib'), '-lOrbbecSDK', '-pthread']),
        ('libdt1jpeg.so', ROOT/'cpp/jpeg_decoder.c', ['cc', '-std=c11', '-O2', '-Wall', '-Wextra', '-fPIC', '-shared'], ['-ljpeg']),
    ]
    for name, source, compiler, libs in jobs:
        binary = folder/name
        dependencies = (ROOT/'cpp/pipe_output.hpp').read_bytes() if name == 'rgbd_capture' else b''
        signature = hashlib.sha256(source.read_bytes()+dependencies+str(SDK).encode()).hexdigest()
        stamp = folder/(name+'.sha256')
        if binary.is_file() and stamp.is_file() and stamp.read_text() == signature:
            continue
        temp = folder/(name+f'.{os.getpid()}.building')
        try:
            subprocess.run(compiler+[str(source)]+libs+['-o', str(temp)], check=True, timeout=120)
            os.replace(temp, binary)
            stamp.write_text(signature)
        finally:
            temp.unlink(missing_ok=True)
    return folder/'rgbd_capture'


class JpegDecoder:
    def __init__(self):
        self.library = ctypes.CDLL(str(ROOT/'build/libdt1jpeg.so'))
        self.function = self.library.x5_decode_jpeg
        self.function.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
                                  ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_size_t]
        self.function.restype = ctypes.c_int

    def decode(self, data, width, height):
        image = np.empty((height, width, 3), np.uint8)
        message = ctypes.create_string_buffer(512)
        status = self.function(data, len(data), image.ctypes.data, image.nbytes, width, height, message, len(message))
        if status:
            raise ValueError('Corrupt/partial RGB frame: '+message.value.decode(errors='replace'))
        return image


def validate_metadata(meta, cal):
    camera = cal['camera']
    if meta.get('protocol') != 1 or meta.get('alignment') != 'native_depth' or meta.get('frame_sync') is not True:
        raise ValueError('Invalid paired native-depth protocol')
    for key in ('serial', 'firmware', 'depth_work_mode'):
        if meta[key] != camera[key]:
            raise ValueError(f'Camera {key} differs from X5 calibration')
    for stream, size in (('depth', (1280, 800)), ('color', (1280, 720))):
        actual, expected = meta[stream], camera[stream]
        if (actual['width'], actual['height']) != size:
            raise ValueError('Unexpected/cropped '+stream+' profile')
        for key in ('K', 'D_opencv_order', 'distortion_model', 'intrinsic_width', 'intrinsic_height'):
            if not np.allclose(actual[key], expected[key], rtol=0, atol=1e-6):
                raise ValueError('Active calibration mismatch: '+stream+'/'+key)
    if meta['depth']['format_enum'] != 8 or meta['depth']['fps'] != 10:
        raise ValueError('Expected full native Y16 depth at 10 FPS')
    if meta.get('encoding') not in ('mjpeg', 'yuyv'):
        raise ValueError('Unsupported RGB encoding')
    if meta['color']['format_enum'] != {'mjpeg': 5, 'yuyv': 0}[meta['encoding']]:
        raise ValueError('RGB encoding/profile mismatch')
    if not np.allclose(meta['T_color_depth_m'], camera['T_color_depth_m'], atol=1e-7, rtol=0):
        raise ValueError('Factory depth-to-color transform differs from calibration')
    if not np.allclose(meta['depth']['D_opencv_order'], 0):
        raise ValueError('Native depth must have verified zero distortion')
    if not np.allclose(np.array(cal['T_base_color']) @ np.array(meta['T_color_depth_m']),
                       cal['T_base_depth'], atol=2e-6, rtol=0):
        raise ValueError('X5 color/depth world transforms are inconsistent')


def read_exact(stream, count):
    chunks = bytearray()
    while len(chunks) < count:
        part = stream.read(count-len(chunks))
        if not part:
            raise EOFError('Camera bridge ended mid-frame; see camera_stderr.log')
        chunks.extend(part)
    return bytes(chunks)


def read_header(stream):
    line = stream.readline(65537)
    if not line or len(line) > 65536 or not line.endswith(b'\n'):
        raise EOFError('Camera bridge stopped; see camera_stderr.log')
    return json.loads(line)


def log_tail(path, *, start=0, limit=8192):
    """Bounded diagnostic read; start excludes warnings from previous attempts."""
    try:
        with Path(path).open('rb') as stream:
            size = stream.seek(0, os.SEEK_END)
            # The SDK may rotate/truncate its log between capture attempts.
            if start > size:
                start = 0
            stream.seek(max(start, size-limit))
            return stream.read(limit).decode('utf-8', errors='replace').strip()
    except OSError:
        return ''


def capture_error_message(error, stderr='', sdk_log='', *, returncode=None):
    """Expose the bridge's reason, not merely EOF on its output pipe."""
    reason = str(error)
    if isinstance(error, EOFError):
        lines = [line.strip() for line in stderr.splitlines() if line.strip()]
        reason = lines[-1][:700] if lines else reason.split('; see camera_stderr.log')[0]
        if returncode is not None:
            reason += f' (bridge exit {returncode})'
    issues = []
    if 'JPEG frame boundary verification failed' in sdk_log:
        issues.append('corrupt/incomplete MJPEG color frames')
    if ('data size does not match the expectation' in sdk_log or 'data buffer size' in sdk_log):
        issues.append('malformed/truncated camera frame payloads')
    if issues:
        reason += '. Orbbec SDK reports '+', '.join(issues)+'.'
    if issues or 'Corrupt/partial RGB frame' in reason:
        reason += ' Frame warnings alone do not establish a USB cable fault; inspect this attempt\'s capture logs.'
    return reason


def validate_header(header, previous=None, *, now=None, max_skew_ms=40):
    if (header['depth_bytes'] != 1280*800*2 or not 0 < header['color_bytes'] <= 1280*720*4
            or not np.isfinite(header['scale_m']) or not 1e-5 <= header['scale_m'] <= .01):
        raise ValueError('Invalid frame size or depth scale')
    if now is not None and not -.02 <= now-header['received'] <= 1.:
        raise ValueError('Stale camera pipe or inconsistent host clock')
    for key in ('depth_timestamp_us', 'color_timestamp_us'):
        if header[key] <= 0 or (previous is not None and header[key] <= previous[key]):
            raise ValueError('Repeated/backwards '+key)
    if previous is not None and header['sequence'] <= previous['sequence']:
        raise ValueError('Repeated/backwards frame sequence')
    skew = abs(header['depth_timestamp_us']-header['color_timestamp_us'])/1000.
    return skew <= max_skew_ms


@dataclass(frozen=True)
class FramePair:
    header: dict
    color: np.ndarray
    depth: np.ndarray


class Camera:
    def __init__(self, cal, folder, *, color_fps=30, encoding='mjpeg', max_skew_ms=40):
        self.cal, self.folder = cal, Path(folder)
        self.color_fps, self.encoding, self.max_skew_ms = color_fps, encoding, max_skew_ms
        self.meta = self.latest = self.error = self.process = None
        self.count = self.skipped_sync = self.corrupt_frames = 0
        self.sdk_log_offsets = {}
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.thread = threading.Thread(target=self._run, name='rgbd-capture', daemon=True)

    def start(self):
        self.thread.start()

    def snapshot(self):
        with self.lock:
            return self.latest

    def _run(self):
        ownership = None
        try:
            (ROOT/'build').mkdir(exist_ok=True)
            ownership = (ROOT/'build/camera.lock').open('a')
            try:
                fcntl.flock(ownership, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError('Another DT1 camera session is running. Close its windows first.') from None
            binary = build()
            decoder = JpegDecoder()
            self.folder.mkdir(parents=True, exist_ok=True)
            self.sdk_log_offsets = {path: path.stat().st_size for path in (self.folder/'sdk_logs').glob('*') if path.is_file()}
            with (self.folder/'camera_stderr.log').open('wb') as log:
                if self.stop_event.is_set():
                    return
                self.process = subprocess.Popen([str(binary), self.cal['camera']['serial'], str(self.color_fps), self.encoding],
                                                stdout=subprocess.PIPE, stderr=log, cwd=self.folder)
                stream = self.process.stdout
                meta = read_header(stream)
                validate_metadata(meta, self.cal)
                (self.folder/'camera_metadata.json').write_text(json.dumps(meta, indent=2)+'\n')
                self.meta = meta
                previous = None
                bad_run = 0
                last_good = time.monotonic()
                while not self.stop_event.is_set():
                    header = read_header(stream)
                    synced = validate_header(header, previous, now=time.monotonic(), max_skew_ms=self.max_skew_ms)
                    color_bytes = read_exact(stream, header['color_bytes'])
                    depth_bytes = read_exact(stream, header['depth_bytes'])
                    previous = header
                    if not synced:
                        self.skipped_sync += 1
                        if time.monotonic()-last_good > 5:
                            raise ValueError('No RGB/depth pair within the configured timestamp tolerance for five seconds')
                        continue
                    try:
                        if self.encoding == 'mjpeg':
                            color = decoder.decode(color_bytes, 1280, 720)
                        else:
                            if len(color_bytes) != 1280*720*2:
                                raise ValueError('Incomplete YUYV frame')
                            color = cv2.cvtColor(np.frombuffer(color_bytes, np.uint8).reshape(720, 1280, 2), cv2.COLOR_YUV2BGR_YUYV)
                    except ValueError:
                        self.corrupt_frames += 1
                        bad_run += 1
                        if bad_run >= 20:
                            raise
                        continue
                    bad_run = 0
                    last_good = time.monotonic()
                    depth = np.frombuffer(depth_bytes, '<u2').reshape(800, 1280)
                    color.setflags(write=False)
                    with self.lock:
                        self.latest = FramePair(header, color, depth)
                        self.count += 1
        except Exception as exc:
            if not self.stop_event.is_set():
                # Wait for this attempt's stderr to finish before reading its cause.
                self._terminate()
                stderr = log_tail(self.folder/'camera_stderr.log') if self.process is not None else ''
                paths = sorted((self.folder/'sdk_logs').glob('*'))[-4:] if self.process is not None else []
                sdk_log = '\n'.join(log_tail(path, start=self.sdk_log_offsets.get(path, 0)) for path in paths)
                reason = capture_error_message(exc, stderr, sdk_log,
                                               returncode=None if self.process is None else self.process.poll())
                self.error = reason+(' [capture log: '+str(self.folder/'camera_stderr.log')+']' if self.process is not None else '')
        finally:
            self._terminate()
            if ownership is not None:
                ownership.close()

    def _terminate(self):
        process = self.process
        if process is not None and process.poll() is None:
            try:
                process.terminate()
            except ProcessLookupError:
                return
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)

    def close(self):
        self.stop_event.set()
        self._terminate()
        if self.thread.is_alive():
            self.thread.join(timeout=8)


def main():
    parser = argparse.ArgumentParser(description='Camera-only paired RGB/depth diagnostic')
    parser.add_argument('--build-only', action='store_true')
    parser.add_argument('--seconds', type=float, default=8)
    parser.add_argument('--color-fps', type=int, default=30)
    parser.add_argument('--encoding', choices=('mjpeg', 'yuyv'), default='mjpeg')
    args = parser.parse_args()
    if args.build_only:
        print(build())
        return
    cal, _, _ = load_calibration()
    folder = ROOT/'artifacts/probe'
    camera = Camera(cal, folder, color_fps=args.color_fps, encoding=args.encoding)
    camera.start()
    deadline = time.monotonic()+args.seconds
    try:
        while time.monotonic() < deadline and not camera.error:
            time.sleep(.1)
        pair = camera.snapshot()
        print(json.dumps(dict(frames=camera.count, skipped_sync=camera.skipped_sync, corrupt=camera.corrupt_frames,
                              error=camera.error, last_header=None if pair is None else pair.header), indent=2))
        if pair is not None:
            np.savez_compressed(folder/'pair.npz', color=pair.color, depth=pair.depth,
                                header=json.dumps(pair.header), meta=json.dumps(camera.meta))
            cv2.imwrite(str(folder/'rgb.png'), pair.color)
        if camera.error or pair is None:
            raise SystemExit(1)
    finally:
        camera.close()


if __name__ == '__main__':
    main()
