from contextlib import suppress

import numpy as np
import pytest

from slam import Slam
from study.recordings import error, matrix_of, places_of

from .rooms import CAMERA, LEAST_LIKENESS, NUMBERS, SIZE, Room, walk


def new_map(**settings):
    return Slam(CAMERA, SIZE, NUMBERS, LEAST_LIKENESS, **settings)


def follow(room, poses, noise=0.5, wrong=0.1, **settings):
    slam = new_map(**settings)
    lost = sum(not slam.track(room.see(pose, noise, wrong)) for pose in poses)
    slam.finish()
    return slam, lost


def turned_apart(one, other):
    """The angle between two poses, in degrees."""
    turn = matrix_of(one[:4]) @ matrix_of(other[:4]).T
    return np.degrees(np.arccos(np.clip((np.trace(turn) - 1) / 2, -1, 1)))


@pytest.fixture(scope="module")
def known():
    room, poses = Room(), walk(150)
    slam, lost = follow(room, poses)
    return room, poses, slam, lost


def test_perfect_pictures_give_the_exact_path():
    poses = walk(60, 0.4)
    slam, lost = follow(Room(), poses, noise=0, wrong=0)
    assert lost == 0
    assert np.abs(places_of(slam.trajectory()) - places_of(poses)).max() < 1e-3


def test_noise_and_wrong_matches(known):
    _, poses, slam, lost = known
    assert lost == 0
    assert error(places_of(slam.trajectory()), places_of(poses)) < 0.01
    assert max(map(turned_apart, slam.trajectory(), poses)) < 0.5


def test_landmarks_are_where_the_points_are(known):
    room, _, slam, _ = known
    places, times_seen = slam.landmarks()
    steady = places[times_seen >= 3]
    apart = np.linalg.norm(steady[:, None] - room.points[None], axis=2).min(1)
    assert len(steady) > 500 and np.median(apart) < 0.02


def test_adjusting_makes_the_path_better():
    room, poses = Room(1), walk(150)
    with_it, _ = follow(room, poses, noise=1.0)
    without, _ = follow(Room(1), poses, noise=1.0, adjust=False, close_loops=False)
    truth = places_of(poses)
    assert error(places_of(with_it.trajectory()), truth) < 0.8 * error(
        places_of(without.trajectory()), truth
    )


@pytest.mark.parametrize("knows_depths", [True, False])
@pytest.mark.parametrize("wrong", [0.0, 0.5])
def test_finds_single_pictures(known, knows_depths, wrong):
    room, poses, slam, _ = known
    for pose in poses[5::29]:
        found = slam.locate(room.see(pose, 0.5, wrong, knows_depths))
        assert found
        assert np.linalg.norm(places_of(found[0][None]) - places_of(pose[None])) < 0.03
        assert turned_apart(found[0], pose) < 1


def test_does_not_find_another_room(known):
    _, poses, slam, _ = known
    stranger = Room(77)
    assert all(slam.locate(stranger.see(pose)) is None for pose in poses[::10])


def test_finds_itself_again_after_being_covered():
    room, poses = Room(2), walk(120, 0.5)
    slam = new_map()
    states = []
    for k, pose in enumerate(poses):
        seen = room.see(pose, 0.5)
        if 50 <= k < 60:
            seen = type(seen)(seen.pixels[:0], seen.depths[:0], seen.descriptors[:0])
        states.append(slam.track(seen))
    assert not any(states[50:60])
    assert all(states[:50]) and all(states[60:])


def test_a_saved_map_finds_the_same_places(known):
    room, poses, slam, _ = known
    copy = Slam.load(slam.save())
    for pose in poses[::25]:
        found = copy.locate(room.see(pose, 0.3))
        assert np.linalg.norm(places_of(found[0][None]) - places_of(pose[None])) < 0.03


def test_damaged_maps_are_refused_or_used(known):
    """A changed byte may give another answer, but never a crash."""
    room, poses, slam, _ = known
    saved, seen = slam.save(), room.see(poses[0])
    for length in range(0, len(saved), len(saved) // 50):
        with pytest.raises(ValueError):
            Slam.load(saved[:length])
    dice = np.random.default_rng(0)
    for _ in range(100):
        damaged = bytearray(saved)
        damaged[dice.integers(0, len(saved))] = dice.integers(0, 256)
        with suppress(ValueError):
            Slam.load(bytes(damaged)).locate(seen)


def test_the_same_pictures_give_the_same_map():
    poses = walk(60, 0.4)
    paths = [follow(Room(3), poses)[0].trajectory() for _ in range(2)]
    assert np.array_equal(*paths)
