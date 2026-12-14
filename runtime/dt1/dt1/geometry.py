"""Calibrated RGB ray / measured native-depth surface intersection, in metres.

No image resizing assumptions, nearest-global-point search, hole filling or
whole-cymbal planar model. Display simplification never feeds this calculation.
"""
from dataclasses import dataclass
import cv2
import numpy as np


ABOVE_TARGET_M = 0.0762  # Three inches, along the fitted disc's upward unit normal.


def transform(points, matrix):
    matrix = np.asarray(matrix, float)
    return np.asarray(points) @ matrix[:3, :3].T + matrix[:3, 3]


def checked_transform(value):
    matrix = np.asarray(value, float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1], atol=1e-7)
            or not np.allclose(matrix[:3, :3].T @ matrix[:3, :3], np.eye(3), atol=2e-5)
            or abs(np.linalg.det(matrix[:3, :3])-1) > 2e-5):
        raise ValueError('Invalid rigid transform')
    return matrix


def project_color(points, meta):
    """Brown-Conrady/K6 projection without OpenCV's large per-point Jacobian."""
    color = meta['color']
    model = color['distortion_model']
    if model not in (0, 3, 4):
        raise ValueError('Unsupported color distortion model')
    p = transform(points, meta['T_color_depth_m'])
    x, y = p[:, 0]/p[:, 2], p[:, 1]/p[:, 2]
    d = np.zeros(8)
    if model:
        d[:5 if model == 3 else 8] = np.asarray(color['D_opencv_order'])[:5 if model == 3 else 8]
    k1, k2, p1, p2, k3, k4, k5, k6 = d
    r2 = x*x+y*y
    radial = (1+r2*(k1+r2*(k2+r2*k3)))/(1+r2*(k4+r2*(k5+r2*k6)))
    xd = x*radial+2*p1*x*y+p2*(r2+2*x*x)
    yd = y*radial+p1*(r2+2*y*y)+2*p2*x*y
    k = np.asarray(color['K'])
    return np.column_stack((k[0, 0]*xd+k[0, 2], k[1, 1]*yd+k[1, 2])), p[:, 2]


def depth_points(raw, scale, meta):
    z = raw.astype(np.float32)*scale
    valid = (raw > 0) & (raw < 65535) & (z >= .15) & (z <= 5.)
    yy, xx = np.nonzero(valid)
    k = np.asarray(meta['depth']['K'])
    zz = z[yy, xx]
    points = np.column_stack(((xx-k[0, 2])*zz/k[0, 0], (yy-k[1, 2])*zz/k[1, 1], zz))
    return z, valid, yy, xx, points


def ray_hits(origin, direction, triangles):
    """Vectorized two-sided Moller-Trumbore; t uses the supplied ray direction."""
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    e1, e2 = b-a, c-a
    h = np.cross(direction, e2)
    determinant = np.einsum('ij,ij->i', e1, h)
    nonparallel = np.abs(determinant) > 1e-12
    inv = np.divide(1., determinant, out=np.zeros_like(determinant), where=nonparallel)
    s = origin-a
    u = inv*np.einsum('ij,ij->i', s, h)
    q = np.cross(s, e1)
    v = inv*(q @ direction)
    t = inv*np.einsum('ij,ij->i', e2, q)
    good = nonparallel & (u >= -1e-7) & (v >= -1e-7) & (u+v <= 1+1e-7) & (t > 0)
    return np.where(good, t, np.inf)


@dataclass(frozen=True)
class Target:
    pixel: np.ndarray | None
    world: np.ndarray | None
    depth_point: np.ndarray | None
    status: str
    support: int = 0
    spread_mm: float | None = None
    reprojection_px: float | None = None
    patch: np.ndarray | None = None


@dataclass(frozen=True)
class AboveMarker:
    """Derived display point, not a measured surface or a robot destination."""
    world: np.ndarray
    pixel: np.ndarray | None
    offset_world: np.ndarray


def above_target(target, meta, world_transform, disc):
    """Travel 3 inches from red along this pair's fitted disc normal, not world Z.

    The measured red point is the origin; it is not snapped to the estimated
    plane or replaced by the disc center. No current fit means no green marker.
    """
    if (target.world is None or not np.isfinite(target.world).all()
            or disc is None or not disc.valid or disc.normal is None):
        return None
    normal = np.asarray(disc.normal, float)
    if normal.shape != (3,) or not np.isfinite(normal).all():
        return None
    length = np.linalg.norm(normal)
    if length <= 1e-12:
        return None
    normal = normal/length
    if normal[2] < 0:
        normal = -normal
    offset = ABOVE_TARGET_M*normal
    world = np.asarray(target.world, float)+offset
    depth_point = transform(world, np.linalg.inv(np.asarray(world_transform, float)))
    with np.errstate(divide='ignore', invalid='ignore'):
        uv, z = project_color(depth_point.reshape(1, 3), meta)
    pixel = uv[0]
    color = meta['color']
    if (z[0] <= 0 or not np.isfinite(z[0]) or not np.isfinite(pixel).all()
            or not (0 <= pixel[0] < color['width'] and 0 <= pixel[1] < color['height'])):
        pixel = None  # Keep the true 3D position; never clamp an off-screen point.
    for array in (world, pixel, offset):
        if array is not None:
            array.setflags(write=False)
    return AboveMarker(world, pixel, offset)


def locate_target(raw, scale, meta, world_transform, pixel, box, detections=()):
    def missing(reason):
        return Target(pixel, None, None, reason)
    if pixel is None:
        return missing('No current ride target')
    pixel = np.asarray(pixel, float)
    w, h = meta['color']['width'], meta['color']['height']
    if not np.isfinite(pixel).all() or not (0 <= pixel[0] < w and 0 <= pixel[1] < h):
        return missing('Target outside RGB image')
    # Conservative detected-stick occlusion warning; not semantic segmentation.
    for detection in detections:
        if detection.get('class_id') == 1:
            l, t, r, b = detection['box']
            if l-2 <= pixel[0] <= r+2 and t-2 <= pixel[1] <= b+2:
                return missing('Possible stick occlusion at target')
    z, valid, yy, xx, points = depth_points(raw, scale, meta)
    if len(points) == 0:
        return missing('No valid depth')
    uv, color_z = project_color(points, meta)
    # A 6 px search neighborhood only locates native cells; it never snaps the target.
    close = (np.max(np.abs(uv-pixel), axis=1) <= 6) & (color_z > 0)
    close &= (uv[:, 0] >= box[0]) & (uv[:, 0] <= box[2]) & (uv[:, 1] >= box[1]) & (uv[:, 1] <= box[3])
    ids = np.flatnonzero(close)
    if len(ids) < 6:
        return missing('Insufficient measured depth near target')
    dh, dw = raw.shape
    cells = np.concatenate([np.column_stack((yy[ids]+dy, xx[ids]+dx)) for dy, dx in ((0, 0), (-1, 0), (0, -1), (-1, -1))])
    cells = np.unique(cells, axis=0)
    cells = cells[(cells[:, 0] >= 0) & (cells[:, 0] < dh-1) & (cells[:, 1] >= 0) & (cells[:, 1] < dw-1)]
    cy, cx = cells.T
    pixels = np.stack([np.column_stack((cx+dx, cy+dy)) for dx, dy in ((0, 0), (1, 0), (1, 1), (0, 1))], axis=1)
    depths = z[pixels[:, :, 1], pixels[:, :, 0]]
    supported = valid[pixels[:, :, 1], pixels[:, :, 0]].all(axis=1)
    # Do not connect across missing pixels or abrupt foreground/background edges.
    supported &= np.ptp(depths, axis=1) <= .02+.01*np.min(depths, axis=1)
    pixels, depths = pixels[supported], depths[supported]
    if not len(pixels):
        return missing('Depth hole or discontinuity at target')
    k = np.asarray(meta['depth']['K'])
    vertices = np.stack(((pixels[:, :, 0]-k[0, 2])*depths/k[0, 0],
                         (pixels[:, :, 1]-k[1, 2])*depths/k[1, 1], depths), axis=2)
    triangles = np.concatenate((vertices[:, [0, 1, 2]], vertices[:, [0, 2, 3]]))
    color = meta['color']
    d = np.array(color['D_opencv_order'], float)
    if color['distortion_model'] == 0:
        d *= 0
    elif color['distortion_model'] == 3:
        d = d[:5]
    normalized = cv2.undistortPoints(pixel.reshape(1, 1, 2), np.asarray(color['K']), d)[0, 0]
    inverse = np.linalg.inv(np.asarray(meta['T_color_depth_m']))
    origin = inverse[:3, 3]
    direction = inverse[:3, :3] @ np.r_[normalized, 1.]
    distances = ray_hits(origin, direction, triangles)
    best = int(np.argmin(distances))
    if not np.isfinite(distances[best]):
        return missing('No measured surface at this exact RGB ray')
    foreground = (np.max(np.abs(uv-pixel), axis=1) <= 1.5) & (color_z > 0)
    if np.any(color_z[foreground] < distances[best]-(.02+.01*distances[best])):
        return missing('Ambiguous nearer foreground; not substituting a farther surface')
    point = origin+distances[best]*direction
    # Require a coherent neighborhood, but never replace foreground by a farther hit.
    nearby = points[ids]
    same = np.abs(nearby[:, 2]-point[2]) <= .02
    support = int(same.sum())
    if support < 6:
        return missing('Surface intersection lacks consistent support')
    normal = np.cross(triangles[best, 1]-triangles[best, 0], triangles[best, 2]-triangles[best, 0])
    normal /= np.linalg.norm(normal)
    residuals = (nearby[same]-point) @ normal
    spread = float(np.median(np.abs(residuals-np.median(residuals)))*1000)
    back, _ = project_color(point.reshape(1, 3), meta)
    error = float(np.linalg.norm(back[0]-pixel))
    if error > .25:
        return missing('RGB/depth reprojection inconsistency')
    world = transform(point, world_transform)
    return Target(pixel, world, point, 'Measured surface (local triangle interpolation)', support, spread, error,
                  transform(triangles[best], world_transform))
