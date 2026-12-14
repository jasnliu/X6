"""Linux camera controls not exposed by OpenCV's VideoCapture properties."""

import os
import struct


# linux/videodev2.h: _IOWR('V', 27/28, struct v4l2_control), 8-byte payload.
VIDIOC_G_CTRL = 0xC008561B
VIDIOC_S_CTRL = 0xC008561C
V4L2_CID_EXPOSURE_AUTO_PRIORITY = 0x009A0903


def set_auto_frame_rate(camera_index: int, enabled: bool) -> dict:
    """Permit/prevent exposure-driven FPS reductions; leave auto exposure alone.

    This control does not open a video stream, so it can also be applied to the
    camera while the detector is already running. Read back to verify acceptance.
    Unsupported drivers raise OSError for the caller to report.
    """
    import fcntl

    device = f"/dev/video{camera_index}"
    fd = os.open(device, os.O_RDWR | os.O_NONBLOCK)
    try:
        value = bytearray(struct.pack("Ii", V4L2_CID_EXPOSURE_AUTO_PRIORITY, 0))
        fcntl.ioctl(fd, VIDIOC_G_CTRL, value, True)
        previous = struct.unpack("Ii", value)[1]
        requested = int(enabled)
        if previous != requested:
            value = bytearray(struct.pack("Ii", V4L2_CID_EXPOSURE_AUTO_PRIORITY, requested))
            fcntl.ioctl(fd, VIDIOC_S_CTRL, value, True)
        value = bytearray(struct.pack("Ii", V4L2_CID_EXPOSURE_AUTO_PRIORITY, 0))
        fcntl.ioctl(fd, VIDIOC_G_CTRL, value, True)
        actual = struct.unpack("Ii", value)[1]
        if actual != requested:
            raise OSError(f"{device} did not accept automatic frame-rate setting {requested}")
        return {"device": device, "previous": previous, "current": actual}
    finally:
        os.close(fd)
