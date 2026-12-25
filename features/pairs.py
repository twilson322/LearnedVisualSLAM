"""Pairs of pictures that show the same thing from two sides. Any photo gives endless pairs: warp
it, change its light, blur it, and the right answer is known for every pixel."""

import cv2
import numpy as np

SIZE = (320, 240)  # width and height
MOST_POINTS = 350


def random_warp(dice, strength=1.0):
    """A homography from the photo to a picture of it from another side."""
    width, height = SIZE
    middle = np.array([width, height]) / 2
    corners = np.array([[0, 0], [width, 0], [width, height], [0, height]], np.float64) - middle
    tilted = corners * (1 + strength * dice.uniform(-0.22, 0.22, (4, 2)))
    angle = strength * dice.normal(0, 0.35)
    turn = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    zoom = np.exp(strength * dice.uniform(-0.45, 0.45))
    shift = strength * dice.uniform(-0.15, 0.15, 2) * SIZE
    moved = zoom * tilted @ turn.T + middle + shift
    return cv2.getPerspectiveTransform(
        (corners + middle).astype(np.float32), moved.astype(np.float32)
    )


def warp_points(warp, points):
    points = np.column_stack([points, np.ones(len(points))]) @ warp.T
    return points[:, :2] / points[:, 2:]


def disturb(dice, image):
    """What cameras do to a picture: light, color, blur from motion, noise and shadows."""
    image = image.astype(np.float32)
    image = image * dice.uniform(0.55, 1.4) + dice.uniform(-25, 25)
    image *= dice.uniform(0.85, 1.15, 3)
    if dice.random() < 0.4:
        slope = np.linspace(dice.uniform(0.4, 1), dice.uniform(0.7, 1.3), image.shape[1])
        image *= slope[None, :, None]
    if dice.random() < 0.5:
        length = int(dice.integers(3, 10))
        kernel = np.zeros((length, length), np.float32)
        angle = dice.uniform(0, np.pi)
        reach = (length - 1) / 2
        step = reach * np.array([np.cos(angle), np.sin(angle)])
        ends = [tuple(int(round(v)) for v in reach + side * step) for side in (-1, 1)]
        cv2.line(kernel, *ends, 1.0)
        image = cv2.filter2D(image, -1, kernel / kernel.sum())
    image += dice.normal(0, dice.uniform(0, 9), image.shape)
    return np.clip(image, 0, 255).astype(np.uint8)


def strongest(response, count, apart=4):
    """The highest peaks that are at least `apart` pixels from each other, best first."""
    peaks = response == cv2.dilate(response, np.ones((2 * apart + 1,) * 2))
    y, x = np.nonzero(peaks & (response > 0))
    order = np.argsort(-response[y, x])[:count]
    return np.column_stack([x[order], y[order]])


def steady_points(photo, seed, warps=12):
    """Corners that are found again after many warps. They teach the network where to look."""
    dice = np.random.default_rng(seed)
    gray = cv2.cvtColor(photo, cv2.COLOR_RGB2GRAY)
    votes = np.zeros(gray.shape, np.float32)
    seen = np.zeros(gray.shape, np.float32)
    for k in range(warps):
        warp = random_warp(dice, 0.7) if k else np.eye(3)
        moved = cv2.warpPerspective(gray, warp, SIZE)
        moved = cv2.GaussianBlur(moved, (0, 0), dice.uniform(0.6, 1.5))
        corners = cv2.cornerMinEigenVal(moved, 5)
        found = strongest(corners * (corners > 0.004 * corners.max()), 600)
        mark = np.zeros(gray.shape, np.float32)
        mark[found[:, 1], found[:, 0]] = 1.0
        mark = cv2.GaussianBlur(mark, (0, 0), 1.0) * 6.28
        back = np.linalg.inv(warp)
        votes += cv2.warpPerspective(mark, back, SIZE)
        seen += cv2.warpPerspective(np.ones_like(mark), back, SIZE)
    steady = np.where(seen >= 3, votes / np.maximum(seen, 1), 0)
    return strongest(steady * (steady > 0.3), MOST_POINTS)
