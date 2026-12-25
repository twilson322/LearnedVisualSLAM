"""Turns pictures into points with descriptors, with the learned network or with ORB, the usual
method without learning."""

import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from slam import Features

from .network import FeatureNetwork, sample, scores
from .pairs import strongest

POINTS = 1000
APART = 4  # pixels between two points
LEAST_SCORE = 0.005


def refine(score, points):
    """Moves each point to the middle of its peak, between the pixels."""
    padded = np.pad(score, 1)
    x, y = points.T
    moves = np.arange(-1, 2)
    window = np.stack([[padded[y + 1 + dy, x + 1 + dx] for dx in moves] for dy in moves])
    window = window / window.sum((0, 1))
    return points + np.column_stack(
        [(window * moves[None, :, None]).sum((0, 1)), (window * moves[:, None, None]).sum((0, 1))]
    )


def depths_at(depth, pixels):
    if depth is None:
        return np.zeros(len(pixels), np.float32)
    x, y = np.clip(pixels.round().astype(int), 0, np.array(depth.shape[::-1]) - 1).T
    return depth[y, x]


class Learned:
    descriptor_size = 64
    least_likeness = int(0.62 * 127**2)

    def __init__(self, weights="models/features.pt"):
        self.network = FeatureNetwork().eval()
        self.network.load_state_dict(torch.load(weights, weights_only=True))
        self.network = self.network.to(memory_format=torch.channels_last)

    def answers(self, image):
        pixels = torch.from_numpy(image.copy()).permute(2, 0, 1)[None].float()
        return self.network(pixels.contiguous(memory_format=torch.channels_last))

    @torch.no_grad()
    def __call__(self, image, depth=None):
        answers, descriptors = self.answers(image)
        score = scores(answers)[0].numpy()
        points = strongest(score * (score > LEAST_SCORE), POINTS, APART)
        points = refine(score, points)
        found = sample(descriptors, torch.from_numpy(points[None]).float())[0].numpy()
        return Features(points, depths_at(depth, points), np.round(127 * found))


class Rounded(Learned):
    """The same network with 8-bit numbers, on the Robot Vision Engine. RVE is the folder of that
    repository."""

    def __init__(self, model="models/features.rve"):
        sys.path.append(os.environ.get("RVE", "../robot-vision-engine"))
        from rve import Engine

        self.engine = Engine(Path(model).read_bytes())

    def answers(self, image):
        return [
            torch.from_numpy(answer).permute(2, 0, 1)[None] for answer in self.engine.run(image)
        ]


class Orb:
    """ORB descriptors are 256 bits. As numbers of 1 and -1, their product counts the bits that
    agree."""

    descriptor_size = 256
    least_likeness = 256 - 2 * 60  # at most 60 different bits

    def __init__(self):
        self.finder = cv2.ORB_create(POINTS, 1.2, 8, fastThreshold=7)

    def __call__(self, image, depth=None):
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        points, bits = self.finder.detectAndCompute(gray, None)
        if bits is None:
            return Features(np.empty((0, 2)), np.empty(0), np.empty((0, 256)))
        order = np.argsort([-point.response for point in points])
        pixels = np.array([points[k].pt for k in order])
        signs = 2 * np.unpackbits(bits[order], 1).astype(np.int8) - 1
        return Features(pixels, depths_at(depth, pixels), signs)
