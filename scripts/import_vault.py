"""Validate a full Kaggle run before making it selectable in the app."""

import csv
import json
from pathlib import Path

import numpy as np
import torch

from scripts.import_tank import install
from vault.game import DELAYS, LENGTHS, MODES, PADS, VERSION, scenarios
from vault.learn import INTERVAL, KINDS, STEPS, evaluate, load, replay
from vault.report import SOURCES, TEST


def validate(root, m):
    saved = list(range(0, STEPS + 1, INTERVAL))
    if (
        m["game"],
        m["steps"],
        m["checkpoints"],
        m["actions"],
        m["kinds"],
        m["n"],
        m["test_start"],
    ) != (VERSION, STEPS, saved, list(PADS), list(KINDS), 100, TEST):
        raise ValueError("Incompatible Vault training settings")
    for name in SOURCES:
        if (root / "source" / name).read_text().strip() != Path(
            name
        ).read_text().strip():
            raise ValueError("Different training source " + name)
    with (root / "episodes.csv").open() as f:
        episodes = list(csv.DictReader(f))
    with (root / "summary.csv").open() as f:
        summary = list(csv.DictReader(f))
    if len(episodes) != len(KINDS) * len(LENGTHS) * len(MODES) * len(
        DELAYS
    ) * 100 or len(summary) * 100 != len(episodes):
        raise ValueError("Incomplete test results")
    seeds = range(TEST, TEST + 100)
    cases = {l: scenarios(seeds, l) for l in LENGTHS}
    for k in KINDS:
        for step in saved:
            net = load(root, k, step)
            if not all(torch.isfinite(p).all() for p in net.parameters()):
                raise ValueError("Nonfinite weights")
            if step in (0, STEPS // 2, STEPS):
                recorded = json.loads((root / k / f"replay_{step}.json").read_text())
                if recorded != replay(net, 466, 5, 2, "memory"):
                    actual = replay(net, 466, 5, 2, "memory")
                    if actual["hits"] != recorded["hits"] or any(
                        a["action"] != b["action"]
                        or not np.allclose(a["probs"], b["probs"], atol=1e-5)
                        for a, b in zip(
                            actual["decisions"], recorded["decisions"], strict=True
                        )
                    ):
                        raise ValueError("Replay mismatch")
        with (root / k / "training.csv").open() as f:
            if int(list(csv.DictReader(f))[-1]["step"]) != STEPS:
                raise ValueError("Incomplete training")
        for row in (r for r in summary if r["kind"] == k):
            length = int(row["length"])
            hits = evaluate(
                net, seeds, length, int(row["delay"]), row["mode"], cases[length]
            )[0]
            if not np.allclose(hits.mean(0), json.loads(row["positions"]), atol=1e-6):
                raise ValueError(
                    f"Benchmark differs for {k}, {length}, {row['mode']}, {row['delay']}"
                )
    print(
        "Reproduced saved replay actions and slot accuracy on",
        len(episodes),
        "test episodes",
    )


if __name__ == "__main__":
    install(Path("runs/vault-download/AGON-Vault.zip"), Path("runs/vault"), validate)
