"""An explicitly inferred flat disc; never replaces measured target geometry."""
from dataclasses import dataclass

import cv2
import numpy as np

from .geometry import transform


@dataclass(frozen=True)
class FlatDisc:
    center: np.ndarray | None
    normal: np.ndarray | None
    radius_m: float | None
    rms_mm: float | None
    samples: int
    status: str

    @property
    def valid(self):
        return self.center is not None

    @property
    def tilt_deg(self):
        return float(np.degrees(np.arccos(np.clip(self.normal[2], 0, 1)))) if self.valid else None

    def summary(self):
        return dict(center_world_m=None if not self.valid else self.center.tolist(),
                    normal_world=None if not self.valid else self.normal.tolist(), radius_m=self.radius_m,
                    tilt_from_world_horizontal_deg=self.tilt_deg, plane_rms_mm=self.rms_mm,
                    samples=self.samples, status=self.status, inferred=True, measured_surface=False,
                    method='area_weighted_plane_and_projected_outline_circle')


def unavailable(reason, samples=0):
    return FlatDisc(None, None, None, None, samples, reason)


def plane_basis(normal):
    axis = np.eye(3)[np.argmin(np.abs(normal))]
    u = np.cross(normal, axis)
    u /= np.linalg.norm(u)
    return u, np.cross(normal, u)


def fit_flat_disc(points, weights=None):
    """Average surface slope by weighted least-squares plane; circle fits its outline.

    No top/bottom solid model is assumed: inputs are the camera-observed blue
    surface. Its bell/curvature contribute to the average, not to a jagged mesh.
    """
    points = np.asarray(points, float).reshape(-1, 3)
    weights = np.ones(len(points)) if weights is None else np.asarray(weights, float)
    good = np.isfinite(points).all(axis=1) & np.isfinite(weights) & (weights > 0)
    points, weights = points[good], weights[good]
    count = len(points)
    if count < 12:
        return unavailable('Flat disc unavailable: insufficient measured surface', count)
    weights = weights/weights.sum()
    origin = np.sum(points*weights[:, None], axis=0)
    offsets = points-origin
    covariance = (offsets*weights[:, None]).T @ offsets
    values, vectors = np.linalg.eigh(covariance)
    if values[1] <= max(1e-10, values[2]*1e-8):
        return unavailable('Flat disc unavailable: surface has no usable 2D extent', count)
    normal = vectors[:, 0]
    if normal[2] < 0:
        normal = -normal  # Consistent world-up sign, not a flipped slope each frame.
    u, v = plane_basis(normal)
    xy = np.column_stack((offsets @ u, offsets @ v))
    outline = cv2.convexHull(xy.astype(np.float32)).reshape(-1, 2).astype(float)
    # Uniform outline spacing avoids overweighting stretches where the noisy
    # hull happens to retain many nearly collinear vertices (or a camera rotation).
    edges = np.roll(outline, -1, axis=0)-outline
    lengths = np.linalg.norm(edges, axis=1)
    cumulative = np.r_[0., np.cumsum(lengths)]
    if cumulative[-1] <= 1e-9 or np.any(lengths <= 0):
        return unavailable('Flat disc unavailable: degenerate outline', count)
    distances = np.arange(256)*cumulative[-1]/256
    indices = np.searchsorted(cumulative, distances, side='right')-1
    outline = outline[indices]+edges[indices]*((distances-cumulative[indices])/lengths[indices])[:, None]
    # Boundary, not all interior points: fitting the latter would shrink the radius.
    design = np.column_stack((2*outline, np.ones(len(outline))))
    circle, _, rank, _ = np.linalg.lstsq(design, np.sum(outline**2, axis=1), rcond=None)
    radius2 = circle[2]+np.dot(circle[:2], circle[:2])
    if rank < 3 or not np.isfinite(radius2) or radius2 <= 0:
        return unavailable('Flat disc unavailable: outline cannot define a circle', count)
    center = origin+circle[0]*u+circle[1]*v
    rms = float(np.sqrt(np.sum(weights*(offsets @ normal)**2))*1000)
    for array in (center, normal):
        array.setflags(write=False)
    return FlatDisc(center, normal, float(np.sqrt(radius2)), rms, count, 'Estimated flat disc (not measured)')


def estimate_disc(raw, scale, meta, world_transform, highlight):
    """Use the selected full-resolution cells, independent of display mesh step."""
    if highlight is None or highlight.native_mask is None:
        return unavailable('Flat disc unavailable: no current blue surface')
    yy, xx = np.nonzero(highlight.native_mask)
    if len(xx) < 12:
        return unavailable('Flat disc unavailable: insufficient measured surface', len(xx))
    k = np.asarray(meta['depth']['K'])
    corners = []
    for dx, dy in ((0, 0), (1, 0), (1, 1), (0, 1)):
        z = raw[yy+dy, xx+dx].astype(float)*scale
        corners.append(np.column_stack(((xx+dx-k[0, 2])*z/k[0, 0], (yy+dy-k[1, 2])*z/k[1, 1], z)))
    a, b, c, d = corners
    weights = (np.linalg.norm(np.cross(b-a, c-a), axis=1)
               + np.linalg.norm(np.cross(c-a, d-a), axis=1))*.5
    centers = transform((a+b+c+d)*.25, world_transform)
    return fit_flat_disc(centers, weights)


def disc_mesh(disc, segments=128):
    """All triangle vertices lie on exactly one plane; no thickness or depth offset."""
    if not disc.valid:
        return np.empty((0, 3)), np.empty((0, 3), dtype=np.int32)
    u, v = plane_basis(disc.normal)
    angles = np.arange(segments)*2*np.pi/segments
    rim = disc.center+disc.radius_m*(np.cos(angles)[:, None]*u+np.sin(angles)[:, None]*v)
    vertices = np.vstack((disc.center, rim))
    faces = np.column_stack((np.zeros(segments, int), np.arange(segments)+1,
                             (np.arange(segments)+1) % segments+1)).astype(np.int32)
    return vertices, faces
