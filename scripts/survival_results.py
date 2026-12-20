"""Replicate the Survival experiment locally on the original fresh maps."""

from pathlib import Path

import numpy as np
import torch

from tank.report import KINDS, LIMIT, aggregate, matches, read, write
from tank.survival import SAMPLES, load_evader


def run():
    torch.set_num_threads(1)
    root = Path("runs/survival")
    out = Path("runs/tank-report")
    original = read(out / "fresh_scores.csv")
    rows = []
    games = []
    lines = [
        "# Survival specialists",
        "",
        "Final models on 100 fresh moving-opponent maps (480000–480099). The original PPO results use the same maps. Survival requires all 180 ticks without a hit. The controller and shell predictor are evaluated together. Training used one random seed.",
        "",
        "| Model | Difficulty | Original PPO | Shell predictor | Mean seconds |",
        "|---|---|---:|---:|---:|",
    ]
    for k in KINDS:
        net = load_evader(root, k, SAMPLES)
        for hard in [0, 1]:
            results = matches(net, np.arange(480000, 480100), False, hard)
            assert all(
                not r["shots"] and (r["outcome"] != 1 or r["ticks"] == LIMIT)
                for r in results
            )
            games.extend(dict(kind=k, hard=hard, **r) for r in results)
            base = next(
                r
                for r in original
                if r["kind"] == k and r["hard"] == str(hard) and r["battle"] == "0"
            )
            row = dict(
                kind=k, hard=hard, original=int(base["wins"]), **aggregate(results)
            )
            rows.append(row)
            print(row, flush=True)
            lines.append(
                f"| {k} | {'Hard' if hard else 'Standard'} | {row['original']} | {row['wins']} | {row['ticks'] / 15:.2f} |"
            )
    write(out / "survival_matches.csv", games)
    write(out / "survival_scores.csv", rows)
    (out / "Survival.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    run()
