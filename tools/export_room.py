"""Saves a recording for the web page: python3 -m tools.export_room <page folder>

room.bin: colored points in the view of each keyframe, and the path of the camera, three times.
room.map: what is needed to find a picture in the room.   room.mp4: what the camera sees."""

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from features.extract import Rounded
from study.compare import SETTINGS, features_of, run
from study.recordings import SIZE, Recording, fit, matrix_of, places_of

NAME, VISITOR = (
    "room",
    "desk",
)  # the visitor's pictures are from another recording of the same office
STEP = 9  # pixels between two points
FARTHEST = 5.0  # m
VIDEO = (320, 240)
VIDEO_EVERY = 3  # pictures
PHOTOS = 6


def write_video(recording, path):
    command = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{VIDEO[0]}x{VIDEO[1]}",
    ]
    command += [
        "-r",
        "10",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "27",
        "-g",
        "10",
    ]
    command += ["-preset", "slow", "-movflags", "+faststart", "-an", str(path)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for frame in recording.frames[::VIDEO_EVERY]:
            color, _ = recording.read(frame)
            encoder.stdin.write(cv2.resize(color, VIDEO, interpolation=cv2.INTER_AREA).tobytes())


def points_of(recording, frame):
    """Colored points in millimeters, as this camera sees them."""
    color, depth = recording.read(frame)
    color = cv2.GaussianBlur(color, (0, 0), 1.2)
    v, u = np.mgrid[STEP // 2 : SIZE[1] : STEP, STEP // 2 : SIZE[0] : STEP].reshape(2, -1)
    z = depth[v, u]
    near = (z > 0.3) & (z < FARTHEST)
    # Edges of things have no clear depth. Points there would float in the air.
    calm = cv2.dilate(depth, np.ones((5, 5))) - cv2.erode(depth, np.ones((5, 5)))
    near &= calm[v, u] < 0.06 * np.maximum(z, 0.5)
    u, v, z = u[near], v[near], z[near]
    fx, fy, cx, cy = recording.camera
    places = np.column_stack([(u - cx) / fx * z, (v - cy) / fy * z, z])
    return np.round(1000 * places).astype("<i2"), color[v, u]


def upright(poses, recording):
    """Poses of the map in the world of the motion capture system, where up is up."""
    places, truth = places_of(poses), recording.true_places(recording.frames)
    measured = ~np.isnan(truth[:, 0])
    return fit(places[measured], truth[measured])


def cameras_in_world(poses, turn, shift):
    """Rows of 12 numbers: the turn of each camera, row by row, and its place."""
    rows = [
        np.concatenate([(turn @ matrix_of(pose[:4]).T).ravel(), turn @ place + shift])
        for pose, place in zip(poses, places_of(poses), strict=True)
    ]
    return np.array(rows, "<f4")


def main(folder):
    torch.set_num_threads(1)
    cv2.setNumThreads(1)
    folder = Path(folder)
    recording, finder = Recording(NAME), Rounded()
    features = features_of(recording, finder)
    data, info = (
        [],
        {"frames": len(features), "videoEvery": VIDEO_EVERY, "camera": recording.camera},
    )
    keyframes = None
    for setting, choices in SETTINGS.items():
        slam, row = run(recording, features, finder, **choices)
        poses = slam.trajectory()
        if keyframes is None:
            keyframes = slam.keyframes()[1]
            (folder / "data" / "room.map").write_bytes(slam.save(300))
            turn, shift = upright(poses, recording)
            info["turn"], info["shift"] = turn.ravel().tolist(), shift.tolist()
        data.append(cameras_in_world(poses, *upright(poses, recording)))
        info.setdefault("errors", {})[setting] = row["error"]
    truth = recording.true_places(recording.frames).astype("<f4")
    clouds = [points_of(recording, recording.frames[k]) for k in keyframes]
    info["keyframes"] = keyframes.tolist()
    info["counts"] = [len(places) for places, _ in clouds]
    parts = [*data, truth, *(places for places, _ in clouds), *(colors for _, colors in clouds)]
    (folder / "data" / "room.bin").write_bytes(b"".join(part.tobytes() for part in parts))
    write_video(recording, folder / "room.mp4")
    info["photos"] = write_photos(folder)
    (folder / "data" / "room.json").write_text(json.dumps(info))


def write_photos(folder):
    """Pictures from the other recording, and where its camera really was."""
    visitor = Recording(VISITOR)
    chosen = [
        visitor.frames[k] for k in np.linspace(30, len(visitor.frames) - 30, PHOTOS).astype(int)
    ]
    (folder / "photos").mkdir(exist_ok=True)
    for k, frame in enumerate(chosen):
        color, _ = visitor.read(frame)
        path = str(folder / "photos" / f"{k + 1}.jpg")
        cv2.imwrite(path, cv2.cvtColor(color, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 88])
    return visitor.true_places(chosen).tolist()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
