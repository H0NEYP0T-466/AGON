"""Velocity v1. One NumPy simulation for batched training and single-car playback."""

import numpy as np

VERSION = "velocity-1"
TAU = 2 * np.pi
N = 512
LIMIT = 320
STRETCH = 1.5
ACTIONS = ("Throttle", "Left + gas", "Right + gas", "Coast", "Left", "Right", "Brake")
TURN = np.array([0, -1, 1, 0, -1, 1, 0])
ACCEL = np.array([0.36, 0.28, 0.28, 0, 0, 0, -0.56])
RAYS = np.linspace(-1.5, 1.5, 7)
RANGE = np.array([3, 6, 9, 12, 16, 21, 27, 34, 42, 51, 61, 72])
FEATURES = [
    "speed",
    "steering",
    "offset",
    "heading_sin",
    "heading_cos",
    "bend_near",
    "bend_far",
] + [f"ray_{i}" for i in range(7)]
OBS = len(FEATURES)


def tracks(seeds, hard):
    # Integer hash gives reproducible phases, independent of batch order.
    seeds = np.asarray(seeds, dtype=np.int64)[:, None]
    phase = (
        (((seeds + 1) * np.array([121107, 85313, 190027, 163347]) + 317) % 524287)
        / 524287
        * TAU
    )
    theta = np.arange(N) * TAU / N
    amp = np.array([11, 10, 7, 4.5]) if hard else np.array([10, 9, 5, 2.8])
    radii = 87 + np.sum(
        amp[:, None] * np.sin(phase[:, :, None] + np.arange(2, 6)[:, None] * theta),
        axis=1,
    )
    dr = (np.roll(radii, -1, 1) - np.roll(radii, 1, 1)) / (2 * TAU / N)
    tangent = np.arctan2(
        dr * np.sin(theta) + radii * np.cos(theta),
        STRETCH * (dr * np.cos(theta) - radii * np.sin(theta)),
    )
    return radii, tangent


class Velocity:
    """Batched Gymnasium-style API. Reset only completed rows via reset_at."""

    def __init__(self, n=1, hard=False, laps=1):
        if type(laps) is not int or laps < 1:
            raise ValueError("Expected a positive integer lap count")
        self.laps = laps
        self.lap_start = np.zeros(n, dtype=int)
        self.n = n
        self.ids = np.arange(n)
        self.hard = hard
        self.width = 10 if hard else 14
        self.r = np.zeros((n, N))
        self.tangent = np.zeros_like(self.r)
        self.seeds = np.zeros(n, dtype=np.int64)
        for key in ("x", "y", "angle", "speed", "steer", "phase", "progress", "score"):
            setattr(self, key, np.zeros(n))
        self.gates = np.zeros(n, dtype=int)
        self.time = np.zeros(n, dtype=int)

    def reset(self, seed=466, options=None):
        seeds = np.asarray(seed)
        if seeds.ndim == 0:
            seeds = seeds + self.ids
        self.reset_at(self.ids, seeds)
        return self.observe(), {}

    def reset_at(self, ids, seeds):
        if not len(ids):
            return
        self.seeds[ids] = seeds
        self.r[ids], self.tangent[ids] = tracks(seeds, self.hard)
        self.x[ids] = self.r[ids, 0] * STRETCH
        self.angle[ids] = self.tangent[ids, 0]
        for a in (
            self.y,
            self.speed,
            self.steer,
            self.phase,
            self.progress,
            self.score,
            self.gates,
            self.time,
            self.lap_start,
        ):
            a[ids] = 0

    @staticmethod
    def index(phi):
        return np.rint(phi * (N / TAU)).astype(int) % N

    def offset(self):
        return (
            np.hypot(self.x / STRETCH, self.y)
            - self.r[self.ids, self.index(self.phase)]
        )

    def observe(self):
        i = self.index(self.phase)
        t = self.tangent[self.ids, i]
        d = self.angle - t
        a = self.angle[:, None] + RAYS
        x = (self.x[:, None, None] + np.cos(a)[:, :, None] * RANGE) / STRETCH
        y = self.y[:, None, None] + np.sin(a)[:, :, None] * RANGE
        road = self.r[self.ids[:, None, None], self.index(np.arctan2(y, x))]
        hit = np.abs(np.hypot(x, y) - road) >= self.width
        rays = (
            np.where(hit.any(-1), RANGE[np.argmax(hit, axis=-1)], RANGE[-1]) / RANGE[-1]
        )
        return np.column_stack(
            (
                self.speed / 5,
                self.steer,
                self.offset() / self.width,
                np.sin(d),
                np.cos(d),
                np.sin(self.tangent[self.ids, (i + 12) % N] - t),
                np.sin(self.tangent[self.ids, (i + 30) % N] - t),
                rays,
            )
        ).astype("f")

    def step(self, actions):
        a = np.asarray(actions, dtype=int).reshape(self.n)
        self.time += 1
        self.steer = 0.35 * self.steer + 0.65 * TURN[a]
        self.speed = np.clip(
            0.974 * self.speed + ACCEL[a] - 0.09 * np.abs(self.steer), 0, 5
        )
        self.angle += self.steer * np.minimum(0.145, 0.055 * self.speed)
        self.x += self.speed * np.cos(self.angle)
        self.y += self.speed * np.sin(self.angle)
        phi = np.arctan2(self.y, self.x / STRETCH)
        delta = (phi - self.phase + np.pi) % TAU - np.pi
        self.progress += delta / TAU
        self.phase = phi
        lateral = np.abs(self.offset()) / self.width
        crash = lateral >= 1
        gate = (self.progress >= (self.gates + 1) / 12) & ~crash
        self.gates += gate
        # Keep the car, progress and policy history intact across the line.
        crossed = gate & (self.gates % 12 == 0)
        lap = crossed & (self.gates == 12 * self.laps)
        self.lap_start[crossed] = self.time[crossed]
        align = np.cos(self.angle - self.tangent[self.ids, self.index(phi)])
        reward = (
            delta * 8
            + 0.4 * gate
            + 6 * crossed
            - 4 * crash
            - 0.018
            - 0.13 * lateral**2
            - 0.08 * (1 - align)
        )
        self.score += reward
        term = crash | lap
        trunc = (self.time - self.lap_start >= LIMIT) & ~term
        return (
            self.observe(),
            reward.astype("f"),
            term,
            trunc,
            dict(crash=crash, lap=lap),
        )

    def frame(self, j=0):
        return [
            round(float(x[j]), 5)
            for x in (
                self.x,
                self.y,
                self.angle,
                self.speed,
                self.progress,
                self.score,
                self.gates,
            )
        ]

    def geometry(self):
        return dict(
            radii=self.r[0].round(5).tolist(),
            stretch=STRETCH,
            width=self.width,
            rays=RAYS.tolist(),
            reach=int(RANGE[-1]),
            gates=12,
        )

