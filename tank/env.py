"""Gymnasium-style batched Tank Arena. Compile the shared step kernel once per process."""

import ctypes as ct
import subprocess
import tempfile
from pathlib import Path

import numpy as np

VERSION = "tank-5"
HZ = 15
LIMIT = 12 * HZ
MAX_SECONDS = 60
MAX_SHOTS = 30  # At most 15 active shells with the 90-tick lifetime.
OBS = 40
ACTIONS = (
    "Wait",
    "Forward",
    "Reverse",
    "Turn left",
    "Turn right",
    "Fire",
    "Forward left",
    "Forward right",
    "Strafe left",
    "Strafe right",
    "Left + fire",
    "Right + fire",
    "Drive + fire",
)
_temp = tempfile.TemporaryDirectory()
_lib = Path(_temp.name) / "arena.so"
subprocess.run(
    [
        "g++",
        "-std=c++17",
        "-O3",
        "-shared",
        "-fPIC",
        str(Path(__file__).with_name("arena.cpp")),
        "-o",
        str(_lib),
    ],
    check=True,
)
core = ct.CDLL(str(_lib))
ptr = ct.c_void_p
integer = ct.c_int
for f, types in [
    (core.init, [ptr, integer, ptr, ptr, integer, integer, integer, integer]),
    (core.advance_world, [ptr, integer, ptr, ptr, ptr, ptr, ptr, ptr]),
    (core.sensors, [ptr, integer, integer, ptr]),
    (core.snapshot, [ptr, integer, ptr]),
]:
    f.argtypes = types
    f.restype = None


def vec(x, n):
    return np.ascontiguousarray(np.broadcast_to(np.asarray(x, dtype=np.int32), (n,)))


class Arena:
    def __init__(self, n=1, battle=True, hard=False, *, seconds=12, shots=0):
        if not 12 <= seconds <= MAX_SECONDS or not 0 <= shots <= MAX_SHOTS:
            raise ValueError("Invalid Survival duration or shot count")
        if battle is not False and (seconds != 12 or shots):
            raise ValueError("Custom firing and timer require Survival")
        self.limit = seconds * HZ
        self.shots = shots
        self.n = n
        self.mode = -1 if battle is None else int(battle)
        self.hard = -1 if hard is None else int(hard)
        self.world = np.zeros((n, core.world_size()), dtype=np.uint8)
        self.score = np.zeros(n)
        self.script = vec(-1, n)
        self.reset()

    def reset_at(self, ids, seeds):
        i = np.ascontiguousarray(ids, dtype=np.int32).reshape(-1)
        if not len(i):
            return
        if i.min() < 0 or i.max() >= self.n:
            raise IndexError("arena index")
        s = vec(seeds, len(i))
        core.init(
            self.world.ctypes.data,
            len(i),
            i.ctypes.data,
            s.ctypes.data,
            self.mode,
            self.hard,
            self.limit,
            self.shots,
        )
        self.score[i] = 0

    def reset(self, seed=466, options=None):
        self.reset_at(np.arange(self.n), seed)
        return self.observe(), {}

    def observe(self, side=0):
        if side not in (0, 1):
            raise ValueError(side)
        obs = np.empty((self.n, OBS), dtype="f")
        core.sensors(self.world.ctypes.data, self.n, side, obs.ctypes.data)
        if side:
            # Right-side policies use a 180° rotation of world coordinates.
            # Relative bearings, egocentric rays and controls stay unchanged.
            obs[:, :2] = 1 - obs[:, :2]
            obs[:, 2:4] *= -1
            obs[:, 17:35:3] *= -1
            obs[:, 18:35:3] *= -1
            obs[:, 35] = 1 - obs[:, 35]
            obs[:, 36] = 240 / 360 - obs[:, 36]
        return obs

    def step(self, action, other=None, gun=np.nan, gun2=np.nan):
        g, g2 = [
            np.ascontiguousarray(np.broadcast_to(x, (self.n,)), dtype="f")
            for x in (gun, gun2)
        ]
        a = vec(action, self.n)
        b = self.script if other is None else vec(other, self.n)
        reward = np.empty(self.n, dtype="f")
        outcome = np.empty(self.n, dtype=np.int32)
        core.advance_world(
            self.world.ctypes.data,
            self.n,
            a.ctypes.data,
            b.ctypes.data,
            reward.ctypes.data,
            outcome.ctypes.data,
            g.ctypes.data,
            g2.ctypes.data,
        )
        self.score += reward
        return (
            self.observe(),
            reward,
            outcome != 0,
            np.zeros(self.n, bool),
            {"outcome": outcome},
        )

    def state(self):
        out = np.empty((self.n, 102), dtype="f")
        core.snapshot(self.world.ctypes.data, self.n, out.ctypes.data)
        return out

    def frame(self):
        s = self.state()[0]
        return dict(
            actors=s[:12].reshape(2, 6).tolist(),
            shells=[b.tolist() for b in s[12:76].reshape(16, 4) if b[2]],
            guns=s[92:94].tolist(),
            closest=float(s[94]),
            hit_range=float(s[95]),
            direct=bool(s[96]),
            outcome=int(s[-2]),
            bounces=int(s[-1]),
        )

    def walls(self):
        return self.state()[0, 76:92].reshape(4, 4).tolist()
