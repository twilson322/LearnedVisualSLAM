"""The map maker for Python. Build it first: cmake -B build && cmake --build build"""

import ctypes as c
from pathlib import Path

import numpy as np

_FLOATS, _DOUBLES = c.POINTER(c.c_float), c.POINTER(c.c_double)
_INTS, _BYTES, _SIGNED = c.POINTER(c.c_int), c.POINTER(c.c_uint8), c.POINTER(c.c_int8)
_FEATURES = [c.c_int, _FLOATS, _FLOATS, _SIGNED]
_PROTOTYPES = {
    "slam_open": (c.c_void_p, [_DOUBLES, *[c.c_int] * 6]),
    "slam_close": (None, [c.c_void_p]),
    "slam_track": (c.c_int, [c.c_void_p, *_FEATURES]),
    "slam_finish": (None, [c.c_void_p]),
    "slam_locate": (c.c_int, [c.c_void_p, *_FEATURES, _DOUBLES, _INTS, _FLOATS, c.c_int]),
    "slam_frame_count": (c.c_int, [c.c_void_p]),
    "slam_trajectory": (None, [c.c_void_p, _DOUBLES]),
    "slam_keyframe_count": (c.c_int, [c.c_void_p]),
    "slam_keyframes": (None, [c.c_void_p, _DOUBLES, _INTS]),
    "slam_landmark_count": (c.c_int, [c.c_void_p]),
    "slam_landmarks": (None, [c.c_void_p, _FLOATS, _INTS]),
    "slam_loop_count": (c.c_int, [c.c_void_p]),
    "slam_save": (c.c_int, [c.c_void_p, c.c_int, _BYTES]),
    "slam_load": (c.c_void_p, [_BYTES, c.c_int]),
}

_library = c.CDLL(str(Path(__file__).parent.parent / "build" / "libslam.so"))
for _name, (_answer, _arguments) in _PROTOTYPES.items():
    getattr(_library, _name).restype = _answer
    getattr(_library, _name).argtypes = _arguments


def _pointer(array, kind):
    return array.ctypes.data_as(kind)


class Features:
    """The points of one picture, best first: pixels, depths in meters (0 if unknown) and
    descriptors."""

    def __init__(self, pixels, depths, descriptors):
        self.pixels = np.ascontiguousarray(pixels, np.float32).reshape(-1, 2)
        self.depths = np.ascontiguousarray(depths, np.float32)
        self.descriptors = np.ascontiguousarray(descriptors, np.int8)
        if not len(self.pixels) == len(self.depths) == len(self.descriptors):
            raise ValueError("every point needs a pixel, a depth and a descriptor")

    def without_depths(self):
        return Features(self.pixels, np.zeros_like(self.depths), self.descriptors)

    def pointers(self):
        return (
            len(self.pixels),
            _pointer(self.pixels, _FLOATS),
            _pointer(self.depths, _FLOATS),
            _pointer(self.descriptors, _SIGNED),
        )


class Slam:
    """`camera` is (fx, fy, cx, cy) and `size` is (width, height). Poses are rows of 7 numbers, turn
    (w, x, y, z) and shift, that take the world into the camera."""

    def __init__(
        self, camera, size, descriptor_size, least_likeness, close_loops=True, adjust=True
    ):
        camera = np.array(camera, np.float64)
        self._map = _library.slam_open(
            _pointer(camera, _DOUBLES), *size, descriptor_size, least_likeness, close_loops, adjust
        )

    @classmethod
    def load(cls, saved):
        slam = cls.__new__(cls)
        saved = np.frombuffer(saved, np.uint8)
        slam._map = _library.slam_load(_pointer(saved, _BYTES), len(saved))
        if not slam._map:
            raise ValueError("this is not a map")
        return slam

    def __del__(self):
        if getattr(self, "_map", None):
            _library.slam_close(self._map)

    def track(self, features):
        """Takes the next picture. False means that the camera is lost."""
        return bool(_library.slam_track(self._map, *features.pointers()))

    def finish(self):
        _library.slam_finish(self._map)

    def locate(self, features, with_matches=False, room=2000):
        """The pose of a single picture, how many landmarks agree with it, and the most similar
        keyframe. None if it can not be found. The matches are rows of a pixel and a place in the
        world."""
        pose, keyframe = np.empty(7), c.c_int()
        matched = np.empty((room, 5), np.float32)
        agreeing = _library.slam_locate(
            self._map,
            *features.pointers(),
            _pointer(pose, _DOUBLES),
            c.byref(keyframe),
            _pointer(matched, _FLOATS),
            room,
        )
        if not agreeing:
            return None
        answer = (pose, agreeing, keyframe.value)
        return (*answer, matched[:agreeing]) if with_matches else answer

    def trajectory(self):
        poses = np.empty((_library.slam_frame_count(self._map), 7))
        _library.slam_trajectory(self._map, _pointer(poses, _DOUBLES))
        return poses

    def keyframes(self):
        count = _library.slam_keyframe_count(self._map)
        poses, frames = np.empty((count, 7)), np.empty(count, np.int32)
        _library.slam_keyframes(self._map, _pointer(poses, _DOUBLES), _pointer(frames, _INTS))
        return poses, frames

    def landmarks(self):
        count = _library.slam_landmark_count(self._map)
        places, times_seen = np.empty((count, 3), np.float32), np.empty(count, np.int32)
        _library.slam_landmarks(self._map, _pointer(places, _FLOATS), _pointer(times_seen, _INTS))
        return places, times_seen

    def loops(self):
        return _library.slam_loop_count(self._map)

    def save(self, most_features=400):
        saved = np.empty(_library.slam_save(self._map, most_features, None), np.uint8)
        _library.slam_save(self._map, most_features, _pointer(saved, _BYTES))
        return saved.tobytes()
