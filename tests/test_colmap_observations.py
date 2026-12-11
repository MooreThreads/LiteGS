import json
from pathlib import Path
import struct
import sys
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image
from plyfile import PlyData

if __name__ == "__main__":
    # Direct execution puts tests/ on the import path. Include the checkout containing litegs/.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from litegs.io_manager import load_colmap_result
from litegs.io_manager.colmap import load_pointcloud
from litegs.training.tailor.colmap_observations import ObservationScene


BIG_ID = 2**40 + 13
CAMERAS = [(5, "PINHOLE", 1, (40, 60, 50, 40)), (12, "SIMPLE_RADIAL", 2, (64, 50, 40, 0.01))]
FRAMES = [
    (79, "z.png", 12, ()),
    (3, "b é.png", 12, (99, 99, BIG_ID)),
    (42, "a.png", 5, (7,)),
    (11, "c.png", 5, (BIG_ID,)),
]
ASCII_FRAMES = [(iid, "b.png" if iid == 3 else name, cid, ids) for iid, name, cid, ids in FRAMES]
POINTS = [
    (BIG_ID, (1.123456789, 2, 3), ((3, 2), (11, 0))),
    (7, (4, 5, 6), ((42, 0),)),
    (99, (7, 8, 9), ((3, 0), (3, 1))),
]
SPLIT = {"train": ["z.png", "c.png", "b é.png"], "test": ["a.png"]}


def write_scene(root, binary, cameras=CAMERAS, frames=FRAMES):
    sparse = root / "sparse/0"
    sparse.mkdir(parents=True)
    images = root / "images"
    images.mkdir()
    names = {iid: name for iid, name, _, _ in frames}
    split = {"train": [names[i] for i in (79, 11, 3)], "test": [names[42]]}
    (root / "train_test_split.json").write_text(json.dumps(split))

    def write_records(name, records):
        if binary:
            (sparse / (name + ".bin")).write_bytes(struct.pack("<Q", len(records)) +
                                                   b"".join(data for _, data in records))
        else:
            (sparse / (name + ".txt")).write_text("\n".join(line for line, _ in records) + "\n",
                                                  encoding="utf-8")

    records = []
    for cid, model, mid, params in cameras:
        header = (cid, model, 100, 80, *params)
        data = struct.pack("<iiQQ", cid, mid, 100, 80) + struct.pack("<" + "d" * len(params), *params)
        records.append((" ".join(map(str, header)), data))
    write_records("cameras", records)

    records = []
    for iid, name, cid, ids in frames:
        pose = (0.5, 0.5, 0.5, 0.5, 1, 2, 3)
        header = (iid, *pose, cid)
        points = [(iid + 0.25, k - 0.5, pid) for k, pid in enumerate(ids)]
        text = " ".join(map(str, (*header, name))) + "\n" + " ".join(f"{x} {y} {pid}" for x, y, pid in points)
        data = struct.pack("<i7di", *header) + name.encode() + b"\0" + struct.pack("<Q", len(ids))
        data += b"".join(struct.pack("<ddq", *point) for point in points)
        records.append((text, data))
        Image.new("RGB", (26, 14) if cid == 12 else (34, 18)).save(images / name)
    write_records("images", records)

    records = []
    for pid, xyz, track in POINTS:
        fields = (pid, *xyz, 100, 150, 200, 0.0)
        text = " ".join(map(str, fields)) + " " + " ".join(f"{iid} {k}" for iid, k in track)
        data = struct.pack("<QdddBBBdQ", *fields, len(track))
        data += b"".join(struct.pack("<ii", *obs) for obs in track)
        records.append((text, data))
    write_records("points3D", records)


class ColmapObservationsTest(unittest.TestCase):
    def assert_training_geometry(self, obs):
        np.testing.assert_array_equal(obs.point_ids, [BIG_ID, 7, 99])
        np.testing.assert_array_equal(obs.xyz, [xyz for _, xyz, _ in POINTS])
        self.assertEqual([v.name for v in obs.views], ["b é.png", "c.png", "z.png"])
        self.assertEqual([v.image_id for v in obs.views], [3, 11, 79])
        self.assertEqual([v.camera_id for v in obs.views], [12, 5, 12])
        self.assertEqual([v.point_rows.tolist() for v in obs.views], [[0, 2], [0], []])
        self.assertEqual([v.size for v in obs.views], [(13, 7), (17, 9), (13, 7)])
        np.testing.assert_allclose([v.normalized_focal for v in obs.views],
                                   np.sqrt(np.array([4096, 2400, 4096]) / 8000))
        for view in obs.views:
            np.testing.assert_array_equal(view.center, [-2, -3, -1])

    def test_encodings_and_ply_cache(self):
        for binary in (False, True):
            with self.subTest(binary=binary), TemporaryDirectory() as tmp:
                root = Path(tmp)
                write_scene(root, binary)
                scene = ObservationScene(root, "images")
                cameras, frames = scene.cameras, scene.frames
                self.assertEqual([f.id for f in frames], [42, 3, 11, 79])
                np.testing.assert_allclose(cameras[12].proj_matrix.diagonal()[:2] * [50, 40], [64, 64])
                train, test = frames[1:], frames[:1]
                self.assert_training_geometry(scene.training_observations(train, test, 2))
                cache = root / "sparse/0/points3D.ply"
                self.assertFalse(cache.exists())
                xyz, rgb = load_pointcloud(root)
                ply = PlyData.read(cache, mmap=False)
                ply["vertex"].data[:] = ply["vertex"].data[::-1].copy()
                ply.write(cache)
                cached = cache.read_bytes()
                cached_xyz, cached_rgb = load_pointcloud(root)
                np.testing.assert_array_equal(cached_xyz, xyz[::-1])
                np.testing.assert_array_equal(cached_rgb, rgb[::-1])
                self.assert_training_geometry(scene.training_observations(train, test, 2))
                self.assertEqual(cache.read_bytes(), cached)

                (root / "sparse/0" / ("points3D.bin" if binary else "points3D.txt")).unlink()
                with self.assertRaisesRegex(FileNotFoundError, "points3D"):
                    scene.training_observations(train, test, 2)

    def test_other_single_focal_models(self):
        for model, mid, params in (("SIMPLE_PINHOLE", 0, (64, 50, 40)),
                                   ("RADIAL", 3, (64, 50, 40, 0.01, 0.001))):
            for binary in (False, True):
                with self.subTest(model=model, binary=binary), TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    write_scene(root, binary, [CAMERAS[0], (12, model, mid, params)])
                    scene = ObservationScene(root, "images")
                    frames = scene.frames
                    np.testing.assert_allclose(scene.cameras[12].proj_matrix.diagonal()[:2] * [50, 40], [64, 64])
                    self.assert_training_geometry(scene.training_observations(frames[1:], frames[:1], 2))

    def test_default_camera_policy(self):
        for model, mid, params in (("SIMPLE_PINHOLE", 0, (64, 50, 40)),
                                   ("SIMPLE_RADIAL", 2, (64, 50, 40, 0.01)),
                                   ("RADIAL", 3, (64, 50, 40, 0.01, 0.001))):
            for binary in (False, True):
                with self.subTest(model=model, binary=binary), TemporaryDirectory() as tmp:
                    root = Path(tmp)
                    write_scene(root, binary, [CAMERAS[0], (12, model, mid, params)], ASCII_FRAMES)
                    self.assertEqual([f.id for f in ObservationScene(root, "images").frames], [42, 3, 11, 79])
                    if binary:
                        cameras, frames, _, _ = load_colmap_result(root, "images")
                        self.assertEqual(set(cameras), {5})
                        self.assertEqual([f.id for f in frames], [42, 11])
                    else:
                        with self.assertRaisesRegex(AssertionError, "assumes PINHOLE"):
                            load_colmap_result(root, "images")

    def test_native_pinhole_and_ply_only(self):
        for binary in (False, True):
            with self.subTest(binary=binary), TemporaryDirectory() as tmp:
                root = Path(tmp)
                cameras = [CAMERAS[0], (12, "PINHOLE", 1, (64, 64, 50, 40))]
                write_scene(root, binary, cameras, ASCII_FRAMES)
                scene = ObservationScene(root, "images")
                native_cameras, native_frames, xyz, rgb = load_colmap_result(root, "images")
                for cid in native_cameras:
                    np.testing.assert_array_equal(scene.cameras[cid].proj_matrix, native_cameras[cid].proj_matrix)
                self.assertEqual([f.id for f in scene.frames], [f.id for f in native_frames])
                for observed, native in zip(scene.frames, native_frames):
                    np.testing.assert_array_equal(observed.xys, native.xys)
                    np.testing.assert_array_equal(observed.view_matrix, native.view_matrix)
                obs = scene.training_observations(native_frames, None, 1)
                self.assertEqual([v.image_id for v in obs.views], [42, 3, 11, 79])
                (root / "sparse/0" / ("points3D.bin" if binary else "points3D.txt")).unlink()
                _, _, cached_xyz, cached_rgb = load_colmap_result(root, "images")
                np.testing.assert_array_equal(cached_xyz, xyz)
                np.testing.assert_array_equal(cached_rgb, rgb)

    def test_native_split_and_resolution(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_scene(root, False)
            scene = ObservationScene(root, "images")
            frames = scene.frames
            split = {"train": ["c.png", "a.png"], "test": ["z.png"]}
            (root / "train_test_split.json").write_text(json.dumps(split))
            train, test = [frames[0], frames[2]], [frames[3]]
            obs = scene.training_observations(train, test, 2)
            self.assertEqual([v.image_id for v in obs.views], [42, 11])
            self.assertEqual([v.point_rows.tolist() for v in obs.views], [[1], [0]])
            reversed_obs = scene.training_observations(train[::-1], test, 2)
            self.assertEqual([v.image_id for v in reversed_obs.views], [11, 42])

            (root / "train_test_split.json").unlink()
            self.assert_training_geometry(scene.training_observations(frames[1:], frames[:1], 2))

            (root / "train_test_split.json").write_text("ignored without a holdout")
            obs = scene.training_observations(frames, None, 1)
            self.assertEqual([v.image_id for v in obs.views], [42, 3, 11, 79])
            self.assertEqual(obs.views[0].point_rows.tolist(), [1])
            self.assertEqual(obs.views[1].size, (26, 14))

    def test_invalid_split(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_scene(root, False)
            scene = ObservationScene(root, "images")
            frames = scene.frames
            for split in ({"train": "b é.png", "test": []},
                          {"train": SPLIT["train"]}, {"train": [], "test": sum(SPLIT.values(), [])},
                          {"train": ["b é.png", "c.png", "c.png"], "test": ["a.png"]},
                          {"train": SPLIT["train"], "test": ["a.png", "b é.png"]},
                          {"train": ["unknown.png", "c.png", "z.png"], "test": ["a.png"]}):
                with self.subTest(split=split):
                    (root / "train_test_split.json").write_text(json.dumps(split))
                    with self.assertRaisesRegex(ValueError, "split"):
                        scene.training_observations(frames[1:], frames[:1], 2)
            (root / "train_test_split.json").unlink()
            for train, test in (([], frames), (frames, []), (frames[1:], None), (frames[2:], frames[:1]),
                                (frames[1:], [frames[1]])):
                with self.subTest(train=train, test=test), self.assertRaisesRegex(ValueError, "split"):
                    scene.training_observations(train, test, 2)

    def test_missing_camera_and_tracks(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_scene(root, False)
            scene = ObservationScene(root, "images")
            frames = scene.frames
            sparse = root / "sparse/0"
            (sparse / "points3D.txt").write_text("7 4 5 6 100 150 200 0 42 0\n")
            with self.assertRaisesRegex(ValueError, "no COLMAP point tracks"):
                scene.training_observations(frames[1:], frames[:1], 2)
            (sparse / "points3D.txt").write_text("7 4 5 6 100 150 200 0 404 0\n")
            with self.assertRaisesRegex(ValueError, "unknown image 404"):
                scene.training_observations(frames[1:], frames[:1], 2)
            (sparse / "cameras.txt").write_text("5 PINHOLE 100 80 40 60 50 40\n")
            with self.assertRaisesRegex(ValueError, "camera .*12"):
                ObservationScene(root, "images")
            with (sparse / "cameras.txt").open("a") as file:
                file.write("12 OPENCV 100 80 64 64 50 40 0 0 0 0\n")
            with self.assertRaisesRegex(ValueError, "camera .*12"):
                ObservationScene(root, "images")


if __name__ == "__main__":
    unittest.main()
