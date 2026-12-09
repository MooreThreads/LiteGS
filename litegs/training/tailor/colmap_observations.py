from array import array
import json
from pathlib import Path
import struct
from typing import NamedTuple

import numpy as np

from ...data import ImageFrame, PinHoleCameraInfo
from ...io_manager.colmap import Camera, __read_intrinsics_binary as _read_binary_cameras


class ViewObservations(NamedTuple):
    name: str
    image_id: int
    camera_id: int
    center: np.ndarray
    size: tuple[int, int]  # Loaded width, height
    normalized_focal: float
    point_rows: np.ndarray  # Rows of the source xyz array, independent of PLY order


class TrainingObservations(NamedTuple):
    point_ids: np.ndarray
    xyz: np.ndarray
    views: list[ViewObservations]


def _point_tracks(sparse):
    binary = sparse / "points3D.bin"
    if binary.is_file():
        # Skip the three RGB bytes and the eight-byte reprojection error.
        header = struct.Struct("<Q3d11xQ")
        with binary.open("rb") as file:
            count, = struct.unpack("<Q", file.read(8))
            for _ in range(count):
                point_id, x, y, z, length = header.unpack(file.read(header.size))
                track = file.read(8 * length)
                if len(track) != 8 * length:
                    raise ValueError(f"Incomplete COLMAP track for point {point_id}")
                yield point_id, (x, y, z), (iid for iid, _ in struct.iter_unpack("<ii", track))
        return
    with (sparse / "points3D.txt").open(encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split()
            if len(fields) < 8 or (len(fields) - 8) % 2:
                raise ValueError(f"Incomplete COLMAP point record for {fields[0]}")
            yield int(fields[0]), map(float, fields[1:4]), map(int, fields[8::2])


def _text_cameras(path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line and not line.startswith("#"):
                cid, model, width, height, *params = line.split()
                yield Camera(int(cid), model, int(width), int(height), np.array(params, dtype=np.float64))


def _text_images(path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            fields = line.split(maxsplit=9)
            pose = np.array(fields[1:8], dtype=np.float64)
            points = file.readline().split()
            if len(points) % 3:
                raise ValueError(f"Incomplete COLMAP 2D observation for image {fields[0]}")
            xy = np.array([points[::3], points[1::3]], dtype=np.float64).T
            yield int(fields[0]), pose[:4], pose[4:], int(fields[8]), fields[9], xy


def _binary_images(path):
    header = struct.Struct("<i7di")
    point2d = np.dtype([("xy", "<f8", (2,)), ("point_id", "<i8")])
    with path.open("rb") as file:
        count, = struct.unpack("<Q", file.read(8))
        for _ in range(count):
            fields = header.unpack(file.read(header.size))
            name = bytearray()
            for byte in iter(lambda: file.read(1), b"\0"):
                if not byte:
                    raise ValueError("Unterminated COLMAP image name")
                name.extend(byte)
            length, = struct.unpack("<Q", file.read(8))
            points = np.frombuffer(file.read(length * point2d.itemsize), dtype=point2d, count=length)
            yield fields[0], fields[1:5], fields[5:8], fields[8], name.decode("utf-8"), points["xy"]


def _validate_split(path, registered, training, test):
    if not training or (test is not None and not test):
        raise ValueError("The split needs training views and, with --eval, held-out views")
    frames = training if test is None else [*training, *test]
    selected = {f.id: (f.camera_id, f.name) for f in frames}
    if (len(selected) != len(frames) or len({f.name for f in frames}) != len(frames)
            or not selected.items() <= registered.items()):
        raise ValueError("The split must select distinct registered COLMAP frames with unique names")
    if test is None or not path.is_file():
        if len(selected) != len(registered):
            raise ValueError("The default split must include every registered COLMAP frame")
        return
    split = json.loads(path.read_text(encoding="utf-8"))
    for key, group in (("train", training), ("test", test)):
        names = split.get(key) if isinstance(split, dict) else None
        if (not isinstance(names, list) or not all(isinstance(n, str) for n in names)
                or len(names) != len(group) or set(names) != {f.name for f in group}):
            raise ValueError(f"train_test_split.json has an invalid {key} list for the selected frames")


class ObservationScene:
    """Read an undistorted COLMAP scene explicitly for training-view observations."""

    def __init__(self, source, image_dir):
        self.source = Path(source)
        sparse = self.source / "sparse/0"
        if (sparse / "cameras.bin").is_file() and (sparse / "images.bin").is_file():
            cameras = _read_binary_cameras(sparse / "cameras.bin").values()
            images = _binary_images(sparse / "images.bin")
        else:
            cameras = _text_cameras(sparse / "cameras.txt")
            images = _text_images(sparse / "images.txt")

        self.cameras = {}
        self._focal = {}
        for camera in cameras:
            if camera.model == "PINHOLE":
                params = camera.params
            elif camera.model in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
                # The supplied images are already undistorted. These records store (f, cx, cy, ...).
                params = camera.params[[0, 0, 1, 2]]
            else:
                continue
            self.cameras[camera.id] = PinHoleCameraInfo(camera.id, camera.width, camera.height, params)
            self._focal[camera.id] = np.sqrt(params[0] * params[1] / (camera.width * camera.height))

        self.frames = []
        for image_id, qvec, tvec, camera_id, name, xy in images:
            if camera_id not in self.cameras:
                raise ValueError(f"Image {name!r} needs a supported COLMAP camera (ID {camera_id})")
            frame = ImageFrame(image_id, qvec, tvec, camera_id, name, str(self.source / image_dir / name), xy)
            self.frames.append(frame)
        self.frames.sort(key=lambda frame: frame.name)

    def training_observations(self, training_frames, test_frames, resolution):
        """Read sparse tracks for LiteGS's selected frames, in their supplied order.

        Pass None for test_frames when training uses every view. Point rows always
        index the returned source xyz, independently of the initialization PLY.
        """
        registered = {f.id: (f.camera_id, f.name) for f in self.frames}
        _validate_split(self.source / "train_test_split.json", registered, training_frames, test_frames)
        rows = {frame.id: array("i") for frame in training_frames}
        point_ids = array("Q")
        coordinates = array("d")
        for row, (point_id, xyz, image_ids) in enumerate(_point_tracks(self.source / "sparse/0")):
            point_ids.append(point_id)
            coordinates.extend(xyz)
            for image_id in image_ids:
                if image_id not in registered:
                    raise ValueError(f"COLMAP track for point {point_id} references unknown image {image_id}")
                image_rows = rows.get(image_id)
                if image_rows is not None and (not image_rows or image_rows[-1] != row):
                    image_rows.append(row)
        if not any(rows.values()):
            raise ValueError("Training views have no COLMAP point tracks in sparse/0/points3D")

        views = []
        for frame in training_frames:
            height, width = frame.load_image(resolution).shape[-2:]
            views.append(ViewObservations(frame.name, frame.id, frame.camera_id, frame.camera_center,
                                          (width, height), self._focal[frame.camera_id],
                                          np.frombuffer(rows[frame.id], dtype=np.intc)))
        return TrainingObservations(np.frombuffer(point_ids, dtype=np.uint64),
                                    np.frombuffer(coordinates, dtype=np.float64).reshape(-1, 3), views)
