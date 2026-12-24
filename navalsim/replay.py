"""Replay files: gzipped JSON, one frame per decision step, recorded from the run itself."""

import gzip
import json

import numpy as np

from navalsim.schema import MAP_M, TYPES
from navalsim.sighting import shared_contacts, side_sightings
from navalsim.state import STAT, damage_tier

VERSION = 1
ACTIVE, WITHDRAWN, SUNK = 0, 1, 2


def meta_of(state, class_names):
    """Fixed facts about one battle. Call on its starting state."""
    present = np.flatnonzero(np.asarray(state.alive))
    side, class_id = np.asarray(state.side), np.asarray(state.class_id)
    type_id, stats = np.asarray(state.type_id), np.asarray(state.class_stats)
    return {
        "map_m": int(MAP_M),
        "night": bool(state.night),
        "ships": [{"slot": int(i), "side": int(side[i]), "class": class_names[class_id[i]],
                   "type": TYPES[type_id[i]],
                   "length_m": round(float(stats[i, STAT["length_m"]]), 1)} for i in present],
    }


def _round(values):
    return np.round(np.asarray(values, np.float64), 1).tolist()


def frame_of(state, meta, events=None):
    """One moment. Ships are listed in the order of meta["ships"]."""
    slots = [ship["slot"] for ship in meta["ships"]]
    alive = np.asarray(state.alive)[slots]
    withdrawn = np.asarray(state.withdrawn)[slots]
    health = np.asarray(state.health)[slots]
    tier = np.asarray(damage_tier(state.health))[slots]
    fired = np.flatnonzero(np.asarray(state.fired_this_step)[slots]).tolist()
    seen = np.asarray(side_sightings(state))[:, slots]
    contacts = shared_contacts(state)
    known = np.asarray(contacts.known)[:, slots]
    pos = np.asarray(contacts.pos)[:, slots]
    heading = np.asarray(contacts.heading)[:, slots]
    age = np.asarray(contacts.age_s)[:, slots]
    pool = state.torpedoes
    alive_index = np.flatnonzero(np.asarray(pool.alive))
    alive_index = alive_index[np.argsort(np.asarray(pool.torp_id)[alive_index], kind="stable")]
    t_pos = np.asarray(pool.pos, np.float64)[alive_index]
    t_vel = np.asarray(pool.vel, np.float64)[alive_index]
    t_id = np.asarray(pool.torp_id)[alive_index]
    t_side = np.asarray(pool.side)[alive_index]
    t_speed = np.linalg.norm(t_vel, axis=-1)
    t_heading = np.degrees(np.arctan2(t_vel[:, 0], t_vel[:, 1])) % 360.0
    torpedoes = [
        [int(t_id[k]), int(t_side[k]), round(float(t_pos[k, 0]), 1),
         round(float(t_pos[k, 1]), 1), round(float(t_heading[k]), 1) % 360.0,
         round(float(t_speed[k]), 1)]
        for k in range(len(alive_index))
    ]
    frame = {
        "t": int(state.t),
        "pos": _round(np.asarray(state.pos)[slots]),
        "heading": _round(np.asarray(state.heading_deg)[slots]),
        "speed": _round(np.asarray(state.speed)[slots]),
        "health": np.round(health.astype(np.float64), 3).tolist(),
        "tier": tier.astype(int).tolist(),
        "fired": fired,
        "status": [SUNK if not a else WITHDRAWN if w else ACTIVE for a, w in zip(alive, withdrawn)],
        "seen": [np.flatnonzero(seen[s]).tolist() for s in (0, 1)],
        "contacts": [[[int(i), *_round(pos[s, i]), _round(heading[s, i]), int(age[s, i])]
                      for i in np.flatnonzero(known[s])] for s in (0, 1)],
        "torpedoes": torpedoes,
    }
    if events is not None:
        frame["events"] = events
    return frame


def write_replay(path, frames, meta):
    document = {"version": VERSION, "meta": meta, "frames": frames}
    with gzip.open(path, "wt", encoding="utf-8") as f:
        json.dump(document, f, allow_nan=False, separators=(",", ":"))


def read_replay(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        document = json.load(f)
    if document.get("version") != VERSION:
        raise ValueError(f"unsupported replay version: {document.get('version')!r}")
    return document["meta"], document["frames"]
