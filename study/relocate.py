"""Finds single pictures of one recording in the map of another one, also when they are damaged:
python3 -m study.relocate"""

import json
from pathlib import Path

import cv2
import numpy as np
import torch

from .compare import KINDS, features_of, run
from .recordings import Recording, fit, places_of

RESULTS = Path("results/relocate.json")
MAP, PICTURES = "desk", "desk 2"  # the same office, filmed twice
EVERY = 5
CLOSE = 0.10  # m, a picture counts as found within this distance


def dark(image, _):
    return (image * 0.25).astype(np.uint8)


def blurred(image, _):
    kernel = np.zeros((15, 15), np.float32)
    kernel[7] = 1 / 15
    return cv2.filter2D(image, -1, kernel)


def noisy(image, dice):
    return np.clip(image + dice.normal(0, 25, image.shape), 0, 255).astype(np.uint8)


def covered(image, dice):
    """A black patch over half of the picture."""
    height, width = image.shape[:2]
    left, image = dice.integers(0, width // 2), image.copy()
    image[:, left : left + width // 2] = 0
    return image


def tilted(image, _):
    height, width = image.shape[:2]
    turn = cv2.getRotationMatrix2D((width / 2, height / 2), 45, 1)
    return cv2.warpAffine(image, turn, (width, height))


DAMAGES = {
    "as filmed": None,
    "dark": dark,
    "blurred": blurred,
    "noisy": noisy,
    "half covered": covered,
}
DAMAGES |= {"tilted by 45°": tilted}


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    known, new = Recording(MAP), Recording(PICTURES)
    frames = new.frames[::EVERY]
    truth = new.true_places(frames)
    rows = []
    for kind, make in KINDS.items():
        finder = make()
        slam, _ = run(known, features_of(known, finder), finder)
        turn, shift = fit_to_truth(slam, known)
        for damage, change in DAMAGES.items():
            misses = []
            for k, frame in enumerate(frames):
                color, _ = new.read(frame)
                color = change(color, np.random.default_rng(k)) if change else color
                found = slam.locate(finder(color))
                if np.isnan(truth[k, 0]):
                    continue
                misses.append(np.inf)
                if found:
                    misses[-1] = np.linalg.norm(
                        turn @ places_of(found[0][None])[0] + shift - truth[k]
                    )
            misses = np.array(misses)
            answered = misses[np.isfinite(misses)]
            row = {
                "points": kind,
                "damage": damage,
                "pictures": len(misses),
                "found": float((misses < CLOSE).mean()),
            }
            row |= {
                "wrong": float((answered >= CLOSE).sum() / len(misses)),
                "miss": float(np.median(answered)),
            }
            rows.append(row)
            print(row, flush=True)
    RESULTS.write_text(json.dumps(rows, indent=1))


def fit_to_truth(slam, recording):
    places, truth = places_of(slam.trajectory()), recording.true_places(recording.frames)
    measured = ~np.isnan(truth[:, 0])
    return fit(places[measured], truth[measured])


if __name__ == "__main__":
    main()
