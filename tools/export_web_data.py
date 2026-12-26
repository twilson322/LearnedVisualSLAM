"""Turns the saved studies into the project page's data and README.md.

python3 -m tools.export_web_data <page folder> <projects.json>

Run the studies, `python3 -m tools.export_room <page folder>` and `python3 -m pytest -q tests >
results/tests.txt` first. It stops if a result no longer supports what the page says."""

import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

from features.extract import POINTS, Learned
from features.network import DESCRIPTOR
from slam import Slam
from study.recordings import SIZE, Recording, matrix_of
from study.relocate import CLOSE

from .page_export import require, study, write

SLUG = "learned-visual-slam"
TRAINING_PHOTOS = 4800
# Translation error in cm, from table III of the paper on ORB-SLAM2 (Mur-Artal and Tardos, 2017).
PUBLISHED = {"desk": 1.6, "desk 2": 2.2, "room": 4.7, "large desk": 0.9, "office": 1.0}
TITLES = {"xyz": "Small motions", "desk": "Desk", "desk 2": "Desk, faster", "room": "Whole room"}
TITLES |= {"large desk": "Around a large desk", "office": "Around two desks"}
PAIR = ("desk", 60, 95)  # a recording and two of its pictures
LINES = 45


def table(columns, rows):
    return {"type": "table", "columns": columns, "rows": rows}


def one(value):
    return f"{value:.1f}"


class Results:
    def __init__(self):
        self.runs = {
            (row["recording"], row["points"], row["setting"]): row for row in study("compare")
        }
        self.places = {(row["damage"], row["points"]): row for row in study("relocate")}
        self.drift, self.speed = study("drift"), study("speed")

    def error(self, recording, points="learned", setting="full"):
        return 100 * self.runs[recording, points, setting]["error"]

    def errors(self, points):
        return np.array([self.error(name, points) for name in TITLES])

    def found(self, points, damaged_only=False):
        rows = [row for (damage, p), row in self.places.items() if p == points]
        return 100 * np.mean(
            [row["found"] for row in rows if not damaged_only or row["damage"] != "as filmed"]
        )


def accuracy_chart(results):
    def cell(name, points):
        row = results.runs[name, points, "full"]
        return one(100 * row["error"]) if not row["lost"] else f"lost for {row['lost'] / 30:.0f} s"

    rows = [
        [
            title,
            cell(name, "learned"),
            cell(name, "orb"),
            one(PUBLISHED[name]) if name in PUBLISHED else "none given",
        ]
        for name, title in TITLES.items()
    ]
    return table(["Error in cm", "Learned points", "ORB points", "ORB-SLAM2, paper"], rows)


def loops_chart(drift):
    known = [
        k
        for k, pair in enumerate(zip(drift["with"], drift["without"], strict=True))
        if None not in pair
    ]
    pick = lambda values: [values[k] for k in known]  # noqa: E731
    series = [("With loop closing", "with", 1), ("Does not", "without", 2)]
    return {
        "type": "line",
        "x": pick(drift["seconds"]),
        "xLabel": "Seconds",
        "yLabel": "Position error, cm",
        "series": [
            {"name": name, "y": pick(drift[key]), "color": color} for name, key, color in series
        ],
    }


def damage_chart(results):
    damages = list(dict.fromkeys(damage for damage, _ in results.places))
    share = lambda damage, points: f"{100 * results.places[damage, points]['found']:.0f}%"  # noqa: E731
    rows = [
        [damage[0].upper() + damage[1:], share(damage, "learned"), share(damage, "orb")]
        for damage in damages
    ]
    return table(["Images located", "Learned points", "ORB points"], rows)


def speed_chart(results):
    titles = {"learned": "Learned, original", "rounded": "Learned, 8-bit", "orb": "ORB"}
    rows = [
        [
            title,
            f"{results.speed[points]['find']:.0f} ms",
            f"{results.speed[points]['follow']:.0f} ms",
            f"{results.errors(points).mean():.1f} cm",
        ]
        for points, title in titles.items()
    ]
    return table(["Points", "Finding points", "Tracking", "Error"], rows)


def accuracy_verdict(results):
    learned, orb = results.errors("learned"), results.errors("orb")
    better = int((learned < orb).sum())
    shared = [name for name in TITLES if name in PUBLISHED]
    ours, theirs = (
        np.mean([of(name) for name in shared])
        for of in (lambda name: results.error(name), PUBLISHED.__getitem__)
    )
    return (
        f"In {better} of {len(TITLES)} recordings, the learned points are more accurate than ORB, "
        f"the standard method, in the same program. ORB-SLAM2, a well-known program, averages "
        f"{one(theirs)} cm on the {len(shared)} recordings in its paper, and mine averages {one(ours)} cm."
    )


def markdown(chart):
    rows = [chart["columns"], ["---"] * len(chart["columns"]), *chart["rows"]]
    return "\n".join(f"| {' | '.join(row)} |" for row in rows)


def damage_verdict(results):
    learned, orb = results.places["half covered", "learned"], results.places["half covered", "orb"]
    require(learned["found"] > orb["found"], "ORB does better with covered pictures now")
    wrong = max(row["wrong"] for (_, points), row in results.places.items() if points == "learned")
    require(wrong == 0, "some answers are wrong now")
    return (
        "The difference is largest when half of the image is covered. None of the answers with "
        "learned points was wrong. If too few points match, the program reports that it does not know."
    )


def numbers_for_text(results):
    errors = results.errors("rounded")
    full, no_loops = (results.error("room", setting=setting) for setting in ("full", "no loops"))
    require(no_loops > 2 * full, "recognizing places no longer helps much")
    require(
        all(row["lost"] == 0 for (_, p, _), row in results.runs.items() if p != "orb"),
        "it got lost",
    )
    rounded = results.speed["rounded"]
    parameters = sum(p.numel() for p in Learned().network.parameters())
    any_place = next(iter(results.places.values()))
    return {
        "bestError": one(errors.min()),
        "worstError": one(errors.max()),
        "meanError": one(errors.mean()),
        "recordings": str(len(TITLES)),
        "speed": f"{1000 / (rounded['find'] + rounded['follow']):.0f}",
        "loopGain": f"{no_loops / full:.0f}",
        "foundLearned": f"{results.found('learned', damaged_only=True):.0f}",
        "foundOrb": f"{results.found('orb', damaged_only=True):.0f}",
        "parameters": f"{round(parameters, -3):,}",
        "trainingPhotos": f"{TRAINING_PHOTOS:,}",
        "points": f"{POINTS:,}",
        "numbers": str(DESCRIPTOR),
        "accuracyVerdict": accuracy_verdict(results),
        "damageVerdict": damage_verdict(results),
        "drift": f"{max(v for v in results.drift['without'] if v is not None):.0f}",
        "bounded": f"{np.ceil(max(v for v in results.drift['with'] if v is not None)):.0f}",
        "pictures": str(any_place["pictures"]),
        "close": f"{100 * CLOSE:.0f}",
        "roundedGain": one(results.speed["learned"]["find"] / rounded["find"]),
        "largeDeskError": one(results.error("large desk")),
        "accuracyTable": markdown(accuracy_chart(results)),
    }


def matched_pair(folder):
    """Two pictures from different sides, and some of the points that belong together."""
    name, first, second = PAIR
    recording, finder = Recording(name), Learned()
    slam, seen = Slam(recording.camera, SIZE, finder.descriptor_size, finder.least_likeness), []
    for file, k in (("first", first), ("second", second)):
        color, depth = recording.read(recording.frames[k])
        seen.append(finder(color, depth))
        path = str(folder / "photos" / f"{file}.jpg")
        cv2.imwrite(path, cv2.cvtColor(color, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    slam.track(seen[0])
    pose, count, _, matched = slam.locate(seen[1], with_matches=True)
    fx, fy, cx, cy = recording.camera
    x, y, z = matched[:, 2:].T
    pairs = np.column_stack([fx * x / z + cx, fy * y / z + cy, matched[:, :2]])
    chosen = np.linspace(0, len(pairs) - 1, LINES).astype(int)
    angle = np.degrees(np.arccos((np.trace(matrix_of(pose[:4])) - 1) / 2))
    return {
        "points": pairs[chosen].round(1).tolist(),
        "count": count,
        "turned": round(float(angle)),
    }


def main(page_folder, registry_path):
    folder, results = Path(page_folder), Results()
    shutil.copy("models/features.rve", folder / "data")
    charts = {
        "accuracy": accuracy_chart(results),
        "loops": loops_chart(results.drift),
        "damage": damage_chart(results),
        "speed": speed_chart(results),
    }
    write(
        SLUG,
        folder,
        registry_path,
        numbers_for_text(results),
        charts,
        {"pair": matched_pair(folder)},
    )


if __name__ == "__main__":
    require(len(sys.argv) == 3, __doc__)
    main(*sys.argv[1:])
