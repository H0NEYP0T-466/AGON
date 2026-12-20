"""Original four-pad lock. Observe the flashes, then commit once per slot."""

import numpy as np

VERSION = "sequence-vault-v1"
SYMBOLS = ("Diamond", "Circle", "Triangle", "Square")
PADS = ("North", "East", "South", "West")
LENGTHS = (3, 5, 8, 12, 16)
DELAYS = (0, 2, 6, 12)
MODES = ("memory", "visible", "cleared")


def scenarios(seeds, length):
    # Independent streams keep the pad layout fixed across changes to length.
    codes, layouts = [], []
    for seed in seeds:
        code, layout = np.random.SeedSequence(int(seed)).spawn(2)
        codes.append(np.random.default_rng(code).integers(4, size=length))
        layouts.append(np.random.default_rng(layout).permutation(4))
    return np.array(codes), np.array(layouts)


def score(hits):
    """One decision per slot. A miss locks the vault but the audit continues."""
    return (
        hits * 2.0
        - 1.0
        + 3.0
        * hits.all(-1, keepdims=True)
        * (np.arange(hits.shape[-1]) == hits.shape[-1] - 1)
    )


class Vault:
    def reset(self, seed=466, options=None):
        options = options or {}
        self.length = options.get("length", 3)
        self.delay = options.get("delay", 2)
        self.visible = options.get("visible", False)
        if self.length not in LENGTHS or self.delay not in DELAYS:
            raise ValueError("Unsupported code length or delay")
        codes, layouts = scenarios([seed], self.length)
        self.code, self.layout = codes[0].tolist(), layouts[0].tolist()
        self.tick, self.presses, self.hits = 0, [], []
        return self.observe(), {}

    def observe(self):
        slot = len(self.presses)
        phase = (
            "flash"
            if self.tick < self.length
            else "blank"
            if self.tick < self.length + self.delay
            else "recall"
            if slot < self.length
            else "done"
        )
        cue = None
        if phase == "flash":
            cue = self.code[self.tick]
        elif phase == "recall" and self.visible:
            cue = self.code[slot]
        return {
            "phase": phase,
            "cue": cue,
            "tick": self.tick,
            "pads": self.layout.copy(),
            "position": "center",
            "slot": slot,
            "last": self.presses[-1] if slot else None,
            "feedback": self.hits[-1] if slot else None,
        }

    def step(self, action):
        phase = self.observe()["phase"]
        if phase == "done":
            raise RuntimeError("Vault attempt ended")
        reward = 0.0
        if phase == "recall":
            if action not in range(4):
                raise ValueError("Choose a pad")
            self.hits.append(self.layout[action] == self.code[len(self.presses)])
            self.presses.append(int(action))
            reward = 1.0 if self.hits[-1] else -1.0
            if len(self.hits) == self.length:
                reward = float(score(np.asarray(self.hits))[-1])
        self.tick += 1
        return self.observe(), reward, len(self.hits) == self.length, False, {}

