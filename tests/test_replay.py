import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from helpers import Y0, advance, place, two_ships
from navalsim import demo
from navalsim.replay import frame_of, meta_of, read_replay, write_replay
from navalsim.sighting import update_contacts

DATA = Path(__file__).parent.parent / "data"
META = {"map_m": 150000, "night": False, "ships": [{"side": 0, "class": "iowa", "length_m": 270.4}]}


@pytest.fixture
def three_frames():
    return [{"t": t, "pos": [[1.5, 2.0 + t]], "status": [0]} for t in (0, 20, 40)]


def test_replay_round_trip(tmp_path, three_frames):
    write_replay(tmp_path / "r.json.gz", three_frames, META)
    meta, frames = read_replay(tmp_path / "r.json.gz")
    assert meta == META and frames == three_frames


def test_rejects_an_unknown_format(tmp_path):
    path = tmp_path / "r.json.gz"
    path.write_bytes(gzip.compress(json.dumps({"version": 99}).encode()))
    with pytest.raises(ValueError, match="version"):
        read_replay(path)


def test_meta_lists_only_ships_in_the_battle():
    state = two_ships(10_000)
    meta = meta_of(state, ["alpha"])
    assert meta["map_m"] == 150_000 and meta["night"] is False
    assert [(s["slot"], s["side"], s["class"]) for s in meta["ships"]] == [(0, 0, "alpha"), (50, 1, "alpha")]


def test_frame_records_positions_status_sightings_and_contacts():
    state = update_contacts(two_ships(10_000))
    meta = meta_of(state, ["alpha"])
    now = frame_of(state, meta)
    assert now["pos"] == [[75_000, Y0], [75_000, Y0 + 10_000]]
    assert now["status"] == [0, 0]
    assert now["seen"] == [[1], [0]]          # indices into meta["ships"]
    assert now["contacts"] == [[], []]        # nothing has reached the shared picture yet

    later = frame_of(advance(state, steps=3), meta)
    index, x, y, heading, age = later["contacts"][0][0]
    assert (index, x, y, age) == (1, 75_000, Y0 + 10_000, 60)


def test_frame_marks_sunk_and_withdrawn():
    state = place(two_ships(10_000), 1, y=Y0 - 500)
    meta = meta_of(state, ["alpha"])
    state = state._replace(withdrawn=state.withdrawn.at[1].set(True),
                           alive=state.alive.at[50].set(False))
    assert frame_of(state, meta)["status"] == [0, 1, 2]


def test_demo_writes_a_replay_of_a_moving_fleet_action(tmp_path):
    out = tmp_path / "demo.json.gz"
    demo.main(["--scenario", str(DATA / "scenarios" / "fleet_action.yaml"),
               "--seed", "0", "--steps", "5", "--out", str(out)])
    meta, frames = read_replay(out)
    assert len(meta["ships"]) == 100 and len(frames) == 6
    first, last = np.array(frames[0]["pos"]), np.array(frames[-1]["pos"])
    assert (np.linalg.norm(last - first, axis=1) > 500).all()
    assert len(frames[-1]["health"]) == 100
    assert len(frames[-1]["tier"]) == 100


def test_demo_fires_at_nearest_visible_enemy(tmp_path):
    out = tmp_path / "duel.json.gz"
    demo.main(["--scenario", str(DATA / "scenarios" / "destroyer_duel.yaml"),
               "--seed", "0", "--steps", "80", "--out", str(out)])
    _, frames = read_replay(out)
    assert any(frame["fired"] for frame in frames)
    assert min(min(frame["health"]) for frame in frames) < 1.0


def test_demo_launches_torpedoes_at_nearest_visible_enemy(tmp_path):
    out = tmp_path / "duel_torpedoes.json.gz"
    demo.main(["--scenario", str(DATA / "scenarios" / "destroyer_duel.yaml"),
               "--seed", "0", "--steps", "80", "--out", str(out)])
    _, frames = read_replay(out)
    launched_sides = set()
    for frame in frames:
        launched_sides |= {entry[1] for entry in frame["torpedoes"]}
    assert launched_sides == {0, 1}
