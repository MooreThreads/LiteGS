"""Compute training-view coverage weights and the exploration cap."""
from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np

if TYPE_CHECKING:
    from ..io_manager.colmap_observations import TrainingObservations


_VOXEL_WIDTH_FACTOR = 0.02
_CAP_COEFFICIENT = 62.03708272768537
# Process points in batches to limit temporary array memory during coverage calculations.
_BLOCK_SIZE = 65_536


class TrainingCoverage(NamedTuple):
    weights_by_filename: dict[str, float]
    exploration_cap: int


def _blocks(size):
    for start in range(0, size, _BLOCK_SIZE):
        yield slice(start, min(start + _BLOCK_SIZE, size))


def _distinct_rows(view, point_count):
    rows = np.asarray(view.point_rows)
    if rows.ndim != 1 or rows.dtype.kind not in "iu":
        raise ValueError(f"Expected integer point rows for {view.name!r}")
    if np.any(rows[1:] <= rows[:-1]):
        rows = np.unique(rows)
    if rows.size and (rows[0] < 0 or rows[-1] >= point_count):
        raise ValueError(f"Point row outside the source xyz array for {view.name!r}")
    return rows


def _components(rows_by_view, point_count):
    """Join views through the first observer of each point, preserving input order."""
    first_view = np.full(point_count, -1, dtype=np.int32)
    track_lengths = np.zeros(point_count, dtype=np.int32)
    parents = list(range(len(rows_by_view)))
    new_points = []

    def root(view):
        while parents[view] != view:
            parents[view] = parents[parents[view]]
            view = parents[view]
        return view

    for view, rows in enumerate(rows_by_view):
        previous = first_view[rows]
        unseen = rows[previous < 0]
        new_points.append(unseen)
        first_view[unseen] = view
        track_lengths[rows] += 1
        for other in np.unique(previous[previous >= 0]):
            parents[root(other)] = view

    groups = {}
    for view, rows in enumerate(rows_by_view):
        if rows.size:
            groups.setdefault(root(view), []).append(view)
    for views in groups.values():
        points = np.sort(np.concatenate([new_points[i] for i in views]))
        yield views, points, track_lengths[points]


def _ordered_basis(centered, points, origin):
    """Complete ambiguous axes from cameras, then points in COLMAP source order."""
    def vectors():
        yield centered
        for block in _blocks(len(points)):
            yield points[block] - origin

    scale = max(np.linalg.norm(batch, axis=1).max() for batch in vectors())
    basis = np.zeros((3, 3))
    rank = 0
    for batch in vectors():
        for vector in batch:
            residual = vector.copy()
            axes = basis[:, :rank]
            for _ in range(2):  # Reorthogonalize before accepting a new axis.
                residual -= axes @ (axes.T @ residual)
            length = np.linalg.norm(residual)
            if length > 1e-12 * scale:
                basis[:, rank] = residual / length
                rank += 1
                if rank == 3:
                    return basis
    return basis  # Directions outside the observed span have zero coordinates.


def _camera_frame(centers, weights, points):
    weights = weights / weights.sum()
    origin = weights @ centers
    centered = centers - origin
    covariance = centered.T @ (centered * weights[:, None])
    values, axes = np.linalg.eigh(covariance)
    trace = np.trace(covariance)
    if len(centers) >= 3 and trace > 0 and np.min(np.diff(values)) >= 1e-9 * trace:
        axes = axes[:, ::-1].copy()
        for axis in axes.T:
            z = centered @ axis
            variance = weights @ (z * z)
            score = weights @ (z ** 3)
            if abs(score) <= 1e-12 * variance ** 1.5:
                score = weights @ (np.sign(z) * z * z)
                if abs(score) <= 1e-12 * variance:
                    break
            if score < 0:
                axis *= -1
        else:
            return origin, axes
    return origin, _ordered_basis(centered, points, origin)


def _weighted_median(values, weights):
    """Use the midpoint of the median interval when half the mass lies on each side."""
    order = np.argsort(values, kind="stable")
    mass = weights[order].astype(np.longdouble)
    cumulative = np.cumsum(mass / mass.sum())
    left = np.searchsorted(cumulative, 0.5 - 1e-15, side="left")
    right = np.searchsorted(cumulative, 0.5 + 1e-15, side="right")
    return (values[order[left]] + values[order[right]]) / 2


def _voxel_labels(points, width):
    keys = np.empty(points.shape, dtype=np.int64)
    for block in _blocks(len(points)):
        cells = np.floor(points[block] / width)
        if not np.all(np.abs(cells) < 2**62):
            raise ValueError("SfM coordinates exceed the coverage voxel grid")
        keys[block] = cells
    # Treat each integer triple as one key, including for sparse, widely separated voxels.
    packed = keys.view(np.dtype((np.void, keys.strides[0]))).ravel()
    unique, labels = np.unique(packed, return_inverse=True)
    return labels, len(unique)


def _directional_bins(points, center, rows, voxels):
    bins = np.empty(len(rows), dtype=np.int64)
    for block in _blocks(len(rows)):
        indices = rows[block]
        rays = points[indices] - center
        axis = np.argmax(np.abs(rays), axis=1)
        positive = rays[np.arange(len(indices)), axis] >= 0
        bins[block] = 6 * voxels[indices] + 2 * axis + positive
    return np.unique(bins)


def _component_weights(points, track_lengths, row_to_local, rows_by_view, views):
    centers = np.array([v.center for v in views], dtype=np.float64)
    focal = np.array([v.normalized_focal for v in views], dtype=np.float64)
    if not (np.isfinite(points).all() and np.isfinite(centers).all()):
        raise ValueError("Coverage needs finite observed points and camera centers")
    if not np.all(np.isfinite(focal) & (focal > 0)):
        raise ValueError("Coverage needs positive finite normalized focal lengths")

    shares = np.empty(len(centers))
    depths = np.empty(len(centers))
    for i, source_rows in enumerate(rows_by_view):
        rows = row_to_local[source_rows]
        # Accumulate in source order, as in the published track-share calculation.
        shares[i] = np.cumsum(1.0 / track_lengths[rows])[-1] / len(rows)
        distances = np.empty(len(rows))
        for block in _blocks(len(rows)):
            delta = points[rows[block]] - centers[i]
            distances[block] = np.linalg.norm(delta, axis=1) / focal[i]
        depths[i] = np.median(distances, overwrite_input=True)

    width = _VOXEL_WIDTH_FACTOR * _weighted_median(depths, shares)
    if not np.isfinite(width) or width <= 0:
        raise ValueError("Training component has no positive finite coverage scale")
    origin, axes = _camera_frame(centers, shares, points)
    for block in _blocks(len(points)):
        points[block] = (points[block] - origin) @ axes
    centers = (centers - origin) @ axes
    voxels, count = _voxel_labels(points, width)

    # Revisit each view to keep temporary ray and bin storage bounded by one view.
    def bins_by_view():
        for source_rows, center in zip(rows_by_view, centers):
            yield _directional_bins(points, center, row_to_local[source_rows], voxels)

    visibility = np.zeros(6 * count, dtype=np.int32)
    for bins in bins_by_view():
        visibility[bins] += 1
    return [np.mean(1.0 / visibility[bins]) for bins in bins_by_view()]


def compute_coverage(observations: TrainingObservations) -> TrainingCoverage:
    """Weight each training image by the mean inverse visibility of its directional voxels.

    The exploration cap scales the weighted sum of the images' geometric mean dimensions.
    Images with no observed points receive zero weight.
    """
    views = observations.views
    names = [v.name for v in views]
    if len(set(names)) != len(names):
        raise ValueError("Coverage needs unique training image names")
    point_count = len(observations.xyz)
    rows_by_view = [_distinct_rows(v, point_count) for v in views]
    if not any(rows.size for rows in rows_by_view):
        raise ValueError("Coverage needs at least one training-view SfM observation")
    sizes = np.asarray([v.size for v in views], dtype=np.int64)
    if np.any(sizes <= 0):
        raise ValueError("Coverage needs positive training image dimensions")

    weights = np.zeros(len(views))
    row_to_local = np.empty(point_count, dtype=np.int32)
    for cameras, rows, track_lengths in _components(rows_by_view, point_count):
        row_to_local[rows] = np.arange(len(rows), dtype=np.int32)
        points = np.asarray(observations.xyz[rows], dtype=np.float64)
        weights[cameras] = _component_weights(
            points, track_lengths, row_to_local, [rows_by_view[i] for i in cameras],
            [views[i] for i in cameras],
        )

    weighted_pixels = weights @ np.sqrt(np.prod(sizes, axis=1, dtype=np.int64))
    cap = round(_CAP_COEFFICIENT * float(weighted_pixels))
    return TrainingCoverage(dict(zip(names, map(float, weights))), cap)
