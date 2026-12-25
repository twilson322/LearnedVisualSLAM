"""Recordings of the TUM RGB-D benchmark: color, depth, and the path of the camera from a motion
capture system."""

import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

FOLDER = Path(os.environ.get("TUM", Path.home() / "data" / "tum"))
SIZE = (640, 480)
CAMERAS = {
    1: ((517.3, 516.5, 318.6, 255.3), (0.2624, -0.9531, -0.0054, 0.0026, 1.1633)),
    2: ((520.9, 521.0, 325.1, 249.7), (0.2312, -0.7849, -0.0033, -0.0001, 0.9172)),
    3: ((535.4, 539.2, 320.1, 247.6), (0.0, 0.0, 0.0, 0.0, 0.0)),
}
UNITS_PER_METER = {
    1: 5000.0,
    2: 5208.0,
    3: 5000.0,
}  # camera 2 measures 4% too far, a known error of these files
RECORDINGS = {
    "xyz": "freiburg1_xyz",
    "desk": "freiburg1_desk",
    "desk 2": "freiburg1_desk2",
    "room": "freiburg1_room",
    "large desk": "freiburg2_desk",
    "office": "freiburg3_long_office_household",
}


def read_list(path):
    rows = [line.split() for line in path.read_text().splitlines() if line and line[0] != "#"]
    return np.array([float(row[0]) for row in rows]), [row[1:] for row in rows]


@dataclass
class Frame:
    time: float
    color: Path
    depth: Path


class Recording:
    def __init__(self, name):
        self.folder = FOLDER / f"rgbd_dataset_{RECORDINGS[name]}"
        camera = int(RECORDINGS[name][8])
        self.camera, self.bend = CAMERAS[camera]
        self.units_per_meter = UNITS_PER_METER[camera]
        times, colors = read_list(self.folder / "rgb.txt")
        depth_times, depths = read_list(self.folder / "depth.txt")
        partners = np.abs(times[:, None] - depth_times[None]).argmin(1)
        self.frames = [
            Frame(time, self.folder / color[0], self.folder / depths[k][0])
            for time, color, k in zip(times, colors, partners, strict=True)
            if abs(time - depth_times[k]) < 0.02
        ]
        truth_times, rows = read_list(self.folder / "groundtruth.txt")
        self.truth_times, self.truth = truth_times, np.array(rows, float)
        matrix = np.array(
            [[self.camera[0], 0, self.camera[2]], [0, self.camera[1], self.camera[3]], [0, 0, 1]]
        )
        self._straighten = cv2.initUndistortRectifyMap(
            matrix, np.array(self.bend), None, matrix, SIZE, cv2.CV_16SC2
        )

    def read(self, frame):
        """The color picture without the bend of the lens, and the depth in meters. 0 means
        unknown."""
        color = cv2.cvtColor(cv2.imread(str(frame.color)), cv2.COLOR_BGR2RGB)
        depth = (
            cv2.imread(str(frame.depth), cv2.IMREAD_UNCHANGED).astype(np.float32)
            / self.units_per_meter
        )
        if any(self.bend):
            color = cv2.remap(color, *self._straighten, cv2.INTER_LINEAR)
            depth = cv2.remap(depth, *self._straighten, cv2.INTER_NEAREST)
        return color, depth

    def true_places(self, frames):
        """Where the camera was, in meters. Rows of NaN where nothing was measured."""
        times = np.array([frame.time for frame in frames])
        nearest = np.abs(times[:, None] - self.truth_times[None]).argmin(1)
        places = self.truth[nearest, :3].copy()
        places[np.abs(self.truth_times[nearest] - times) > 0.02] = np.nan
        return places


def matrix_of(turn):
    """The rotation matrix of a quaternion (w, x, y, z)."""
    w, x, y, z = turn
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ]
    )


def places_of(poses):
    """Where cameras are, from poses that take the world into them."""
    return np.array([-matrix_of(pose[:4]).T @ pose[4:] for pose in poses])


def fit(places, truth):
    """The turn and shift that lay a path on the true one as well as possible."""
    middle, true_middle = places.mean(0), truth.mean(0)
    u, _, vt = np.linalg.svd((truth - true_middle).T @ (places - middle))
    turn = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    return turn, true_middle - turn @ middle


def error(places, truth):
    """Root mean square distance to the true path in meters, after the best fit."""
    known = ~np.isnan(truth[:, 0])
    turn, shift = fit(places[known], truth[known])
    return float(np.sqrt((((places[known] @ turn.T + shift) - truth[known]) ** 2).sum(1).mean()))
