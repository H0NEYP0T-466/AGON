"""Check individual live-style CPU replays for accidental self-tags."""

import csv
import json
from itertools import pairwise
from pathlib import Path

import torch

from agon.policy import KINDS
from hide.learn import evaluate, load


def audit(frames):
    moves = escapes = self_tags = approaches = 0
    for before, after in pairwise(frames):
        old, new = before["hider"], after["hider"]
        if old[:2] == new[:2]:
            continue
        moves += 1
        # The seeker moves first. Compare both hider positions to that
        # same seeker position or a pursuit could look like an approach.
        x, y = after["seeker"][:2]
        gap = abs(new[0] - x) + abs(new[1] - y)
        self_tags += int(gap <= 1 or after["outcome"] == 1)
        if after["evading"]:
            escapes += 1
            approaches += int(gap <= abs(old[0] - x) + abs(old[1] - y))
    return {
        "hider_moves": moves,
        "evasive_moves": escapes,
        "unsafe_moves": self_tags,
        "failed_retreats": approaches,
    }


def main():
    torch.set_num_threads(1)
    root = Path("runs/hide")
    meta = json.loads((root / "manifest.json").read_text())
    out = Path("runs/hide-report")
    out.mkdir(exist_ok=True)
    rows = []
    for kind in KINDS[:3]:
        net = load(root, kind, meta["steps"])
        for delay in (2, 10):
            for seed in range(480000, 480100):
                replay = evaluate(net, [seed], delay, record=True)
                check = audit(replay["frames"])
                rows.append({"kind": kind, **replay["result"], **check})
        print(kind, "checked both shutter delays", flush=True)
    with (out / "chases.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    totals = {k: sum(r[k] for r in rows) for k in check}
    print(len(rows), "rounds", totals)
    if totals["unsafe_moves"] or totals["failed_retreats"]:
        raise ValueError("Hider approached during escape or stepped into tag range")


if __name__ == "__main__":
    main()
