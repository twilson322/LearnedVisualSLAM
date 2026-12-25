"""Trains the feature network: python3 -m features.train <folder of photos> [hours]"""

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from .network import CELL, FeatureNetwork, sample, scores
from .pairs import MOST_POINTS, SIZE, disturb, random_warp, steady_points, strongest, warp_points

BATCH = 12
MATCHES = 256  # descriptors that are compared in each pair
SHARPNESS = 14.0  # how strongly the best match has to win
HELD_BACK = 200  # photos that only test the network
WIDTH, HEIGHT = SIZE
CHECKPOINT = Path("build/training.pt")  # an interrupted training continues from here


def prepare(folder):
    """Small photos and their steady points, made once and kept in files."""
    kept = [Path("build") / name for name in ("photos.npy", "points.npy")]
    if not all(path.exists() for path in kept):
        paths = sorted(Path(folder).glob("*.jpg"))
        kept[0].parent.mkdir(exist_ok=True)
        shape = (len(paths), HEIGHT, WIDTH, 3)
        photos = np.lib.format.open_memmap(kept[0], "w+", np.uint8, shape)
        points = np.full((len(paths), MOST_POINTS, 2), -1, np.int16)
        for k, path in enumerate(paths):
            photos[k] = fitted(cv2.imread(str(path))[:, :, ::-1])
            found = steady_points(photos[k], k)
            points[k, : len(found)] = found
        photos.flush()
        np.save(kept[1], points)
    return [np.load(path, mmap_mode="r") for path in kept]


def fitted(photo):
    """The middle of a photo at the size of the training pictures."""
    scale = max(WIDTH / photo.shape[1], HEIGHT / photo.shape[0])
    photo = cv2.resize(photo, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    top, left = (photo.shape[0] - HEIGHT) // 2, (photo.shape[1] - WIDTH) // 2
    return photo[top : top + HEIGHT, left : left + WIDTH]


def labels(points):
    """For each cell, which of its pixels is a point. The last answer means that there is none."""
    answer = np.full((HEIGHT // CELL, WIDTH // CELL), CELL * CELL)
    for x, y in points[::-1].round().astype(int):  # the best point of a cell is written last
        if 0 <= x < WIDTH and 0 <= y < HEIGHT:
            answer[y // CELL, x // CELL] = y % CELL * CELL + x % CELL
    return answer


def places_to_compare(dice, points, warp):
    """Places that are visible in both pictures. Half of them are steady points and half are
    anywhere."""
    anywhere = dice.uniform([0, 0], [WIDTH - 1, HEIGHT - 1], (4 * MATCHES, 2))
    places = np.concatenate([dice.permutation(points)[: MATCHES // 2], anywhere])
    moved = warp_points(warp, places)
    inside = ((moved > 4) & (moved < np.array(SIZE) - 5)).all(1)
    chosen = np.flatnonzero(inside)[:MATCHES]
    chosen = np.resize(chosen, MATCHES) if len(chosen) else np.zeros(MATCHES, int)
    return places[chosen], moved[chosen]


class Pairs(Dataset):
    def __init__(self, photos, points, length):
        self.photos, self.points, self.length = photos, points, length

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        dice = np.random.default_rng((index, 7))
        k = dice.integers(len(self.photos))
        photo, points = np.array(self.photos[k]), self.points[k]
        points = points[points[:, 0] >= 0].astype(np.float64)
        warp = random_warp(dice)
        moved = cv2.warpPerspective(photo, warp, SIZE)
        here, there = places_to_compare(dice, points, warp)
        moved_points = warp_points(warp, points) if len(points) else points
        images = np.stack([disturb(dice, photo), disturb(dice, moved)])
        return (
            images.transpose(0, 3, 1, 2),
            np.stack([labels(points), labels(moved_points)]),
            np.stack([here, there]).astype(np.float32),
        )


def match_loss(ones, others, places):
    """Each descriptor has to be most like the one of the same place. Places close by are neither
    right nor wrong."""
    alike = SHARPNESS * ones @ others.transpose(1, 2)
    close = torch.cdist(places, places) < CELL
    close &= ~torch.eye(MATCHES, dtype=torch.bool)
    alike = alike.masked_fill(close, -1e4)
    target = torch.arange(MATCHES).expand(len(ones), -1)
    forward = F.cross_entropy(alike.transpose(1, 2), target)
    return (forward + F.cross_entropy(alike, target)) / 2


@torch.no_grad()
def judge(network, photos):
    """How often a point is found again within 3 pixels, and how often its descriptor finds the
    right place."""
    network.eval()
    again, right = [], []
    for k, photo in enumerate(photos):
        photo = np.array(photo)
        dice = np.random.default_rng((k, 11))
        warp = random_warp(dice)
        pair = np.stack(
            [disturb(dice, photo), disturb(dice, cv2.warpPerspective(photo, warp, SIZE))]
        )
        answers, descriptors = network(torch.from_numpy(pair).permute(0, 3, 1, 2).float())
        found = [strongest(score.numpy(), 300) for score in scores(answers)]
        ones, others = (
            sample(d[None], torch.from_numpy(p[None]).float())[0]
            for d, p in zip(descriptors, found, strict=True)
        )
        wanted = warp_points(warp, found[0])
        visible = ((wanted > 0) & (wanted < np.array(SIZE) - 1)).all(1)
        if visible.sum() < 10 or not len(others):
            continue
        apart = np.linalg.norm(wanted[visible, None] - found[1][None], axis=2)
        best = (ones @ others.T).argmax(1).numpy()[visible]
        again.append((apart.min(1) < 3).mean())
        possible = apart.min(1) < 3
        right.append((apart[np.arange(len(best)), best] < 3)[possible].mean())
    network.train()
    return float(np.mean(again)), float(np.mean(right))


def main(folder, hours=1.5):
    torch.manual_seed(0)
    torch.set_num_threads(1)  # the loader needs the other core
    photos, points = prepare(folder)
    network = FeatureNetwork().to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(network.parameters(), 2e-3, weight_decay=1e-4)
    first, begin, limit = 0, time.time(), 3600 * hours
    if CHECKPOINT.exists():
        saved = torch.load(CHECKPOINT, weights_only=True)
        network.load_state_dict(saved["network"])
        optimizer.load_state_dict(saved["optimizer"])
        first, begin = saved["step"], begin - saved["seconds"]
    pairs = Pairs(photos[HELD_BACK:], points[HELD_BACK:], 10**7)
    loader = DataLoader(Subset(pairs, range(first * BATCH, len(pairs))), BATCH, num_workers=1)
    for step, (images, wanted, places) in enumerate(loader, first):
        progress = (time.time() - begin) / limit
        if progress >= 1:
            break
        for group in optimizer.param_groups:
            warm = min(1.0, (step + 1) / 200)
            group["lr"] = 2e-3 * warm * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * progress)))
        images = (
            images.transpose(0, 1)
            .flatten(0, 1)
            .float()
            .contiguous(memory_format=torch.channels_last)
        )
        with torch.autocast("cpu", torch.bfloat16):
            answers, descriptors = network(images)
        point_loss = F.cross_entropy(answers.float(), wanted.transpose(0, 1).flatten(0, 1))
        ones, others = descriptors.float().chunk(2)
        here, there = places[:, 0], places[:, 1]
        descriptor_loss = match_loss(sample(ones, here), sample(others, there), here)
        optimizer.zero_grad()
        (point_loss + descriptor_loss).backward()
        torch.nn.utils.clip_grad_norm_(network.parameters(), 5.0)
        optimizer.step()
        if step % 250 == 0:
            again, right = judge(network, photos[:60])
            minutes = (time.time() - begin) / 60
            losses = f"points {point_loss:.3f}  descriptors {descriptor_loss:.3f}"
            print(
                f"{minutes:6.1f} min  step {step}  {losses}  again {again:.3f}  right {right:.3f}",
                flush=True,
            )
            state = {"network": network.state_dict(), "optimizer": optimizer.state_dict()}
            torch.save({**state, "step": step + 1, "seconds": time.time() - begin}, CHECKPOINT)
    again, right = judge(network, photos[:HELD_BACK])
    print(f"found again {again:.3f}  matched right {right:.3f}")
    torch.save(network.state_dict(), "models/features.pt")
    CHECKPOINT.unlink(missing_ok=True)


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    main(sys.argv[1], *(float(hours) for hours in sys.argv[2:]))
