"""How far each map is from the truth, with learned points and with ORB: python3 -m study.compare"""

import json
from pathlib import Path

import cv2
import torch

from features.extract import Learned, Orb, Rounded
from slam import Slam

from .recordings import RECORDINGS, SIZE, Recording, error, places_of

RESULTS = Path("results/compare.json")
KINDS = {"learned": Learned, "rounded": Rounded, "orb": Orb}
SETTINGS = {
    "full": {},
    "no loops": {"close_loops": False},
    "no adjusting": {"adjust": False, "close_loops": False},
}


def features_of(recording, finder):
    return [finder(*recording.read(frame)) for frame in recording.frames]


def run(recording, features, finder, **settings):
    slam = Slam(recording.camera, SIZE, finder.descriptor_size, finder.least_likeness, **settings)
    lost = sum(not slam.track(seen) for seen in features)
    slam.finish()
    places = places_of(slam.trajectory())
    return slam, {
        "error": error(places, recording.true_places(recording.frames)),
        "lost": lost,
        "loops": slam.loops(),
        "keyframes": len(slam.keyframes()[0]),
        "landmarks": len(slam.landmarks()[0]),
    }


def main():
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    rows = json.loads(RESULTS.read_text()) if RESULTS.exists() else []
    done = {(row["recording"], row["points"]) for row in rows}
    for name in RECORDINGS:
        recording = Recording(name)
        for kind, make in KINDS.items():
            if (name, kind) in done:
                continue
            finder = make()
            features = features_of(recording, finder)
            for setting, choices in SETTINGS.items():
                _, row = run(recording, features, finder, **choices)
                row = {
                    "recording": name,
                    "points": kind,
                    "setting": setting,
                    "frames": len(features),
                } | row
                rows.append(row)
                print(
                    f"{name:12} {kind:8} {setting:13} "
                    f"{100 * row['error']:6.2f} cm  lost {row['lost']}",
                    flush=True,
                )
            RESULTS.parent.mkdir(exist_ok=True)
            RESULTS.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
