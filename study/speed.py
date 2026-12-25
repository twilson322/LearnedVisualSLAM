"""Milliseconds for each picture on one core, with nothing else running: python3 -m study.speed"""

import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from slam import Slam

from .compare import KINDS
from .recordings import SIZE, Recording

PICTURES = 400


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    recording = Recording("room")
    pictures = [recording.read(frame) for frame in recording.frames[:PICTURES]]
    times = {}
    for kind, make in KINDS.items():
        finder = make()
        slam = Slam(recording.camera, SIZE, finder.descriptor_size, finder.least_likeness)
        rows = []
        for color, depth in pictures:
            begin = time.perf_counter()
            features = finder(color, depth)
            middle = time.perf_counter()
            slam.track(features)
            rows.append([middle - begin, time.perf_counter() - middle])
        find, follow = 1000 * np.median(rows, 0)
        times[kind] = {"find": find, "follow": follow, "slowest": 1000 * np.max(np.sum(rows, 1))}
        print(kind, times[kind])
    Path("results/speed.json").write_text(json.dumps(times, indent=1))


if __name__ == "__main__":
    main()
