"""How the error grows in the room, with and without recognizing places: python3 -m study.drift"""

import json
from pathlib import Path

import cv2
import numpy as np
import torch

from features.extract import Learned

from .compare import features_of, run
from .recordings import Recording, matrix_of, places_of

NAME = "room"


def drift(slam, recording):
    """The distance to the true path in centimeters, if only the first picture is laid on the
    truth."""
    places, truth = places_of(slam.trajectory()), recording.true_places(recording.frames)
    turn = matrix_of(true_turn(recording)) @ matrix_of(slam.trajectory()[0][:4])
    first = np.flatnonzero(~np.isnan(truth[:, 0]))[0]
    return 100 * np.linalg.norm((places - places[first]) @ turn.T + truth[first] - truth, axis=1)


def true_turn(recording):
    """How the camera was turned in the first picture. The file has the numbers in the order x, y,
    z, w."""
    nearest = np.abs(recording.truth_times - recording.frames[0].time).argmin()
    return np.roll(recording.truth[nearest, 3:7], 1)


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    recording, finder = Recording(NAME), Learned()
    features = features_of(recording, finder)
    times = np.array([frame.time for frame in recording.frames])
    result = {"seconds": np.round(times - times[0], 2)[::5].tolist()}
    for name, choices in (("with", {}), ("without", {"close_loops": False})):
        slam, _ = run(recording, features, finder, **choices)
        error = drift(slam, recording)[::5]
        result[name] = [None if np.isnan(value) else round(float(value), 2) for value in error]
        print(name, "most", np.nanmax(error), "end", error[-1])
    Path("results/drift.json").write_text(json.dumps(result))


if __name__ == "__main__":
    main()
