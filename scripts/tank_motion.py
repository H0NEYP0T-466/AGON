"""Measure actual movement, shots and dodges in individual standard Battles."""

import json
from pathlib import Path

import numpy as np
import torch

from tank.motion import dodges
from tank.report import KINDS, load, matches, write


def audit(net, seed):
    frames = matches(net, [seed], battle=True, record=True)["frames"]
    pos = np.array([[a[:2] for a in f["actors"]] for f in frames])
    travel = np.linalg.norm(np.diff(pos, axis=0), axis=2)
    shots = np.array([f["actors"][0][4] for f in frames])
    result = frames[-1]
    return dict(
        kind=net.kind,
        seed=seed,
        closest=round(result["closest"], 1),
        direct_win=int(result["direct"] and result["outcome"] == 1),
        launch_distance=round(result["hit_range"], 1),
        closed=int(result["closest"] <= 165),
        close_direct_win=int(
            result["direct"] and result["outcome"] == 1 and result["hit_range"] <= 165
        ),
        ticks=len(frames) - 1,
        distance=round(float(travel[:, 0].sum()), 1),
        enemy_distance=round(float(travel[:, 1].sum()), 1),
        fired=int(shots[-1]),
        enemy_fired=int(result["actors"][1][4]),
        moving_shots=int(((np.diff(shots) > 0) & (travel[:, 0] > 0)).sum()),
        dodged=len(dodges(frames)),
        last_second=len(dodges(frames, 15)),
        won=int(result["outcome"] == 1),
    )


def run():
    torch.set_num_threads(1)
    root = Path("runs/tank")
    out = Path("runs/tank-report")
    out.mkdir(exist_ok=True)
    final = json.loads((root / "manifest.json").read_text())["steps"]
    nets = [load(root, k, final) for k in KINDS]
    # Keep illustrative replays separate from benchmark seeds.
    demos = []
    for seed in range(466, 496):
        rows = [audit(net, seed) for net in nets[:3]]
        demos.extend(rows)
        if seed == 466:
            print(rows, flush=True)
        if all(r["close_direct_win"] for r in rows):
            print(
                "Example with three direct wins inside 165 units",
                seed,
                flush=True,
            )
            break
    write(out / "example_replays.csv", demos)
    raw = []
    stats = []
    for net in nets:
        rows = [audit(net, seed) for seed in range(480000, 480100)]
        raw.extend(rows)
        s = dict(
            kind=net.kind,
            rounds=len(rows),
            closed=sum(r["closed"] for r in rows),
            direct_wins=sum(r["direct_win"] for r in rows),
            close_direct_wins=sum(r["close_direct_win"] for r in rows),
            enemy_moved_and_fired=sum(
                r["enemy_distance"] > 0 and r["enemy_fired"] > 0 for r in rows
            ),
            moved_and_fired=sum(r["distance"] > 0 and r["fired"] > 0 for r in rows),
            dodged_and_fired=sum(r["dodged"] > 0 and r["fired"] > 0 for r in rows),
            last_second_and_fired=sum(
                r["last_second"] > 0 and r["fired"] > 0 for r in rows
            ),
            fired_while_moving=sum(r["moving_shots"] > 0 for r in rows),
            won=sum(r["won"] for r in rows),
        )
        print(s, flush=True)
        stats.append(s)
    write(out / "combat_matches.csv", raw)
    write(out / "combat_summary.csv", stats)


if __name__ == "__main__":
    run()
