"""A made-up room of points and a camera that walks through it, so that the right answer is known
exactly."""

import numpy as np

from slam import Features
from study.recordings import matrix_of

CAMERA = (320.0, 320.0, 320.0, 240.0)
SIZE = (640, 480)
NUMBERS = 64  # in a descriptor
LEAST_LIKENESS = 9000


class Room:
    def __init__(self, seed=0, points=4000):
        self.dice = np.random.default_rng(seed)
        wall = self.dice.integers(0, 4, points)
        along, height = self.dice.uniform(-3, 3, points), self.dice.uniform(-1.3, 1.3, points)
        far = 3 + self.dice.uniform(-0.4, 0, points)
        x = np.choose(wall, [along, along, far, -far])
        z = np.choose(wall, [far, -far, along, along])
        self.points = np.column_stack([x, height, z])
        directions = self.dice.normal(0, 1, (points, NUMBERS))
        self.descriptors = 127 * directions / np.linalg.norm(directions, axis=1, keepdims=True)

    def see(self, pose, noise=0.0, wrong=0.0, knows_depths=True):
        """What the camera sees. `wrong` is the share of points with the descriptor of another
        point."""
        p = self.points @ matrix_of(pose[:4]).T + pose[4:]
        fx, fy, cx, cy = CAMERA
        pixels = np.column_stack([fx * p[:, 0] / p[:, 2] + cx, fy * p[:, 1] / p[:, 2] + cy])
        visible = np.flatnonzero(
            (p[:, 2] > 0.2) & (pixels > 0).all(1) & (pixels < np.array(SIZE) - 1).all(1)
        )
        visible = self.dice.permutation(visible)[:900]
        names = visible.copy()
        mixed = self.dice.random(len(names)) < wrong
        names[mixed] = self.dice.permutation(names[mixed])
        pixels = pixels[visible] + noise * self.dice.normal(0, 1, (len(visible), 2))
        depths = p[visible, 2] * (1 + 0.004 * noise * self.dice.normal(0, 1, len(visible)))
        descriptors = self.descriptors[names] + 4 * noise * self.dice.normal(
            0, 1, (len(visible), NUMBERS)
        )
        seen = Features(pixels, depths, np.clip(np.round(descriptors), -127, 127))
        return seen if knows_depths else seen.without_depths()


def walk(steps, turns=1.0, radius=0.8):
    """Poses of a camera that walks in a circle and looks outward. It begins at the identity."""
    poses = []
    for angle in np.linspace(0, 2 * np.pi * turns, steps):
        place = radius * np.array([np.sin(angle), 0.1 * np.sin(3 * angle), np.cos(angle) - 1])
        turn = np.array([np.cos(angle / 2), 0, -np.sin(angle / 2), 0])
        poses.append(np.concatenate([turn, -matrix_of(turn) @ place]))
    return np.array(poses)
