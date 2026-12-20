"""Replay original Kaggle 100k weights on the same layouts as the final results."""

import csv
import json
from pathlib import Path

import numpy as np
import torch

from agon.experiment import model_at
from agon.train import evaluate


def check():
    torch.set_num_threads(1)
    out = Path("runs/comparison")
    out.mkdir(exist_ok=True)
    with (out / "100k.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["training_seed", "model", "track", "finished", "tested", "lap_410048"]
        )
        for root in (Path("runs/velocity"), Path("runs/velocity-cpu")):
            meta = json.loads((root / "manifest.json").read_text())
            for kind in meta["kinds"]:
                net = model_at(root / kind / "100000.pt", kind, 100000)
                for hard in [False, True]:
                    rows = evaluate(net, np.arange(410000, 410100), hard)
                    example = next(row for row in rows if row["seed"] == 410048)
                    writer.writerow(
                        [
                            meta["seed"],
                            kind,
                            "hard" if hard else "standard",
                            sum(r["lap"] for r in rows),
                            len(rows),
                            example["lap"],
                        ]
                    )
                    file.flush()


if __name__ == "__main__":
    check()
