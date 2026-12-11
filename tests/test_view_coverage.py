from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest

import numpy as np


# Import the NumPy module directly so these geometry tests also run without the GPU renderer.
module = Path(__file__).resolve().parents[1] / "litegs/training/tailor/view_coverage.py"
compute_coverage = runpy.run_path(str(module))["compute_coverage"]


def view(name, center, rows, size=(128, 96), focal=1.0):
    return SimpleNamespace(name=name, center=np.array(center, dtype=float), size=size,
                           normalized_focal=focal, point_rows=np.array(rows, dtype=np.int32))


def measure(xyz, views):
    return compute_coverage(SimpleNamespace(xyz=np.asarray(xyz, dtype=float), views=views))


def asymmetric_scene():
    points = np.random.default_rng(123).normal(size=(50, 3)) * [0.5, 0.7, 0.2]
    centers = [[3, 0, 1], [1, 4, 2], [-2, 2, 1], [0, -3, 2]]
    return points, [view(str(i), center, range(len(points))) for i, center in enumerate(centers)]


class ViewCoverageTest(unittest.TestCase):
    def test_signed_pca_and_similarity(self):
        xyz, views = asymmetric_scene()
        result = measure(xyz, views)
        self.assertEqual(result.weights_by_filename, {"0": 1.0, "1": 0.68, "2": 0.68, "3": 1.0})
        self.assertEqual(result.exploration_cap, 23106)
        rotation, _ = np.linalg.qr(np.random.default_rng(7).normal(size=(3, 3)))
        for sign in (1, -1):
            transform = rotation * sign * 2.5
            shift = [4, -1, 8]
            moved = [view(v.name, v.center @ transform + shift, v.point_rows) for v in views]
            self.assertEqual(measure(xyz @ transform + shift, moved), result)

    def test_six_signed_ray_directions(self):
        centers = np.vstack([np.eye(3), -np.eye(3)])
        views = [view(str(i), center, [0], size=(100, 25)) for i, center in enumerate(centers)]
        result = measure([[0, 0, 0]], views)
        self.assertEqual(result.weights_by_filename, {v.name: 1.0 for v in views})
        self.assertEqual(result.exploration_cap, 18611)

    def test_ordered_fallback_for_collinear_cameras(self):
        xyz = np.zeros((1, 3))
        centers = np.array([[-1, -0.8, 0], [-1, -0.9, 0], [-1, -1.1, 0]])
        rotation = np.array([[1, -1, 0], [1, 1, 0], [0, 0, np.sqrt(2)]]) / np.sqrt(2)
        for transform in (np.eye(3), rotation):
            views = [view(str(i), center @ transform, [0]) for i, center in enumerate(centers)]
            result = measure(xyz @ transform, views)
            self.assertEqual(result.weights_by_filename, {"0": 0.5, "1": 0.5, "2": 1.0})
            self.assertEqual(result.exploration_cap, 13754)

    def test_focal_normalized_median_and_loaded_resolution(self):
        xyz = [[1.01, 0, 0], [1.02, 0, 0], [1.08, 0, 0]]
        views = [view("a", [0, 0, 0], [0, 1], (100, 25), 2.03),
                 view("b", [0, 0, 0], [0, 2], (81, 16), 0.209)]
        # Equal track shares give midpoint depth 2.75 and voxel width 0.055.
        # The first two points share a voxel, and only b sees the third.
        result = measure(xyz, views)
        self.assertEqual(result.weights_by_filename, {"a": 0.5, "b": 0.75})
        self.assertEqual(result.exploration_cap, 3226)
        resized = [view(v.name, v.center, v.point_rows, (2 * v.size[0], 2 * v.size[1]), v.normalized_focal)
                   for v in views]
        result = measure(xyz, resized)
        self.assertEqual(result.weights_by_filename, {"a": 0.5, "b": 0.75})
        self.assertEqual(result.exploration_cap, 6452)

    def test_track_shares_set_the_component_scale(self):
        xyz = [[1.0, 0, 0], [1.03, 0, 0], [1.05, 0, 0], [1.07, 0, 0]]
        views = [view("a", [0, 0, 0], range(4), focal=2.0),
                 view("b", [0, 0, 0], [0], focal=0.2), view("c", [0, 0, 0], [0], focal=0.2)]
        result = measure(xyz, views)
        np.testing.assert_allclose(list(result.weights_by_filename.values()), [5 / 6, 1 / 3, 1 / 3],
                                   rtol=0, atol=1e-15)
        self.assertEqual(result.exploration_cap, 10315)

    def test_duplicate_views_and_disjoint_components(self):
        xyz, views = asymmetric_scene()
        base = measure(xyz, views)
        copies = [view(v.name + "-copy", v.center, v.point_rows) for v in views]
        duplicate = measure(xyz, views + copies)
        self.assertEqual(duplicate.exploration_cap, base.exploration_cap)
        for v, copy in zip(views, copies):
            weight = base.weights_by_filename[v.name]
            self.assertEqual(duplicate.weights_by_filename[v.name], weight / 2)
            self.assertEqual(duplicate.weights_by_filename[copy.name], weight / 2)

        # Different point tracks at identical coordinates must use independent voxel grids.
        for copy in copies:
            copy.point_rows += len(xyz)
        interleaved = [v for pair in zip(views, copies) for v in pair]
        disjoint = measure(np.vstack([xyz, xyz]), interleaved)
        self.assertEqual(list(disjoint.weights_by_filename), [v.name for v in interleaved])
        for v, copy in zip(views, copies):
            self.assertEqual(disjoint.weights_by_filename[v.name], base.weights_by_filename[v.name])
            self.assertEqual(disjoint.weights_by_filename[copy.name], base.weights_by_filename[v.name])
        # The combined cap is rounded once, after summing both components.
        self.assertEqual(disjoint.exploration_cap, 46213)

    def test_view_connects_two_existing_components(self):
        xyz = [[1, 0, 0], [1, 0, 0]]
        views = [view(name, [0, 0, 0], rows, size=(1, 1))
                 for name, rows in (("left", [0]), ("right", [1]), ("bridge", [0, 1]))]
        # The bridge joins the two tracks. All three views now see the same directional voxel.
        result = measure(xyz, views)
        self.assertEqual(result.weights_by_filename, {v.name: 1 / 3 for v in views})
        self.assertEqual(result.exploration_cap, 62)

    def test_unused_points_empty_views_and_repeated_incidences(self):
        xyz, views = asymmetric_scene()
        base = measure(xyz, views)
        # These source rows have only held-out observations, so the training views never reference them.
        xyz = np.vstack([xyz, [1e8, -3e8, 5e7], [np.nan, np.nan, np.nan]])
        first = views[0]
        views[0] = view(first.name, first.center, np.tile(first.point_rows[::-1], 2))
        views.append(view("empty", [1e9, 1e9, 1e9], [], size=(4000, 3000)))
        result = measure(xyz, views)
        self.assertEqual(result.weights_by_filename, {**base.weights_by_filename, "empty": 0.0})
        self.assertEqual(result.exploration_cap, base.exploration_cap)

    def test_unusable_capture(self):
        xyz = [[0, 0, 0]]
        for views, error in (
            ([], "observation"),
            ([view("empty", [1, 0, 0], [])], "observation"),
            ([view("coincident", xyz[0], [0])], "scale"),
            ([view("bad focal", [1, 0, 0], [0], focal=0)], "focal"),
            ([view("missing point", [1, 0, 0], [-1])], "Point row"),
            ([view("same", [1, 0, 0], [0]), view("same", [2, 0, 0], [0])], "unique"),
        ):
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                measure(xyz, views)


if __name__ == "__main__":
    unittest.main()
