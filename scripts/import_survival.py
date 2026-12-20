"""Only activate a full, consistent set of Survival weights and results."""

from pathlib import Path
from hashlib import sha256

import torch

from scripts.import_tank import install
from tank.report import SOURCES, KINDS, VERSION, read, aggregate
from tank.learn import checkpoints
from tank.survival import load_evader, SAMPLES


def validate(root, meta):
    if (
        meta["game"],
        meta["task"],
        meta["steps"],
        meta["seed"],
        meta["checkpoints"],
    ) != (VERSION, "survival", SAMPLES, 470, checkpoints(SAMPLES)):
        raise ValueError("Wrong Survival training configuration")
    # The original export predates optional replay settings. Its manifest
    # pins the exact file inventory and hashes verified by the ZIP importer.
    original = (
        sha256((root / "manifest.json").read_bytes()).hexdigest()
        == "0d10e620924efe93b786eceafa78b56434ae1d2b8be97688a338c426b6fa1a58"
    )
    for src in (*SOURCES, "tank/survival.py"):
        if original and src in ("tank/arena.cpp", "tank/env.py", "tank/learn.py"):
            continue
        if (root / "source" / src).read_text().strip() != Path(src).read_text().strip():
            raise ValueError("Different training source " + src)
    for k in KINDS:
        for step in meta["checkpoints"]:
            net = load_evader(root, k, step)
            if not all(torch.isfinite(p).all() for p in net.parameters()):
                raise ValueError("Nonfinite weights")
        if [int(r["step"]) for r in read(root / k / "training.csv")] != list(
            range(10000, SAMPLES + 1, 10000)
        ):
            raise ValueError("Missing training data")
    keys = ("kind", "step", "battle", "hard", "reset")
    groups = {
        (k, str(step), "0", str(hard), str(reset)): []
        for k in KINDS
        for step in (0, SAMPLES // 2, SAMPLES)
        for hard in (0, 1)
        for reset in ([0, 1] if hard and step == SAMPLES else [0])
    }
    for row in read(root / "episodes.csv"):
        key = tuple(row.pop(k) for k in keys)
        groups[key].append({k: float(v) for k, v in row.items()})
    for row in read(root / "summary.csv"):
        data = groups.pop(tuple(row.pop(k) for k in keys))
        if (
            [r["seed"] for r in data] != list(range(410000, 410100))
            or any(
                r["shots"] or (r["outcome"] == 1 and r["ticks"] != 180) for r in data
            )
            or aggregate(data) != {k: float(v) for k, v in row.items()}
        ):
            raise ValueError("Incorrect Survival data")
    if groups or not all(
        (root / f"survival.{ext}").is_file() for ext in ("png", "pdf")
    ):
        raise ValueError("Missing reports")


if __name__ == "__main__":
    install(
        Path("runs/survival-download/AGON-Survival.zip"),
        Path("runs/survival"),
        validate,
    )
