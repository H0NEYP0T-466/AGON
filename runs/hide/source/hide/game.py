"""Batched, deterministic Hide & Seek. Frames contain spectator-only fields."""

import ctypes as ct
import subprocess
import tempfile
from pathlib import Path

import numpy as np

VERSION = "hide-2"
LIMIT, HZ, OBS = 96, 6, 19
WIDTH, HEIGHT = 29, 19
ACTIONS = ("East", "South", "West", "North", "Turn left", "Turn right", "Wait")
HIDERS = ("Hold", "Relocate", "Double back")
_temp = tempfile.TemporaryDirectory()
_lib = Path(_temp.name) / "world.so"
subprocess.run(
    [
        "g++",
        "-std=c++17",
        "-O3",
        "-fPIC",
        "-shared",
        str(Path(__file__).with_name("world.cpp")),
        "-o",
        str(_lib),
    ],
    check=True,
)
core = ct.CDLL(str(_lib))
P, I = ct.c_void_p, ct.c_int
for f, args in [
    (core.init, [P, I, P, P, I, I]),
    (core.sensors, [P, I, P]),
    (core.advance_world, [P, I, P, P, P]),
    (core.stats, [P, I, P]),
    (core.snapshot, [P, P, P, I]),
]:
    f.argtypes = args
    f.restype = None


class Rooms:
    def __init__(self, n=1, mode=-1, delay=2):
        if mode not in (-1, 0, 1, 2) or delay not in (-1, 2, 10):
            raise ValueError("Unknown scenario")
        self.n, self.mode, self.delay = n, mode, delay
        self.world = np.zeros((n, core.world_size()), dtype=np.uint8)
        self.score = np.zeros(n)
        self.reset()

    def reset_at(self, ids, seeds):
        ids = np.ascontiguousarray(ids, dtype=np.int32).reshape(-1)
        if not len(ids):
            return
        if ids.min() < 0 or ids.max() >= self.n:
            raise IndexError("arena index")
        seeds = np.ascontiguousarray(np.broadcast_to(seeds, ids.shape), dtype=np.int32)
        core.init(
            self.world.ctypes.data,
            len(ids),
            ids.ctypes.data,
            seeds.ctypes.data,
            self.mode,
            self.delay,
        )
        self.score[ids] = 0

    def reset(self, seed=466, options=None):
        self.reset_at(np.arange(self.n), seed)
        return self.observe(), {}

    def observe(self):
        x = np.empty((self.n, OBS), np.float32)
        core.sensors(self.world.ctypes.data, self.n, x.ctypes.data)
        return x

    def step(self, action):
        a = np.ascontiguousarray(np.broadcast_to(action, (self.n,)), dtype=np.int32)
        if a.min() < 0 or a.max() >= len(ACTIONS):
            raise ValueError("Invalid action")
        r = np.empty(self.n, np.float32)
        outcome = np.empty(self.n, np.int32)
        core.advance_world(
            self.world.ctypes.data,
            self.n,
            a.ctypes.data,
            r.ctypes.data,
            outcome.ctypes.data,
        )
        self.score += r
        return (
            self.observe(),
            r,
            outcome != 0,
            np.zeros(self.n, bool),
            {"outcome": outcome},
        )

    def stats(self):
        s = np.empty((self.n, 8), np.int32)
        core.stats(self.world.ctypes.data, self.n, s.ctypes.data)
        return s

    def frame(self, prep=-1):
        d = np.empty(11, np.int32)
        cells = np.empty(WIDTH * HEIGHT, np.uint8)
        core.snapshot(self.world.ctypes.data, d.ctypes.data, cells.ctypes.data, prep)
        return {
            "seeker": d[:3].tolist(),
            "hider": d[3:6].tolist(),
            "visible": bool(d[6]),
            "returns": int(d[7]),
            "outcome": int(d[8]),
            "closed": bool(d[9]),
            "evading": bool(d[10]),
            "cells": "".join(map(str, cells.tolist())),
        }

