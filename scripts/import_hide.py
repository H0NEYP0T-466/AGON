"""Verify Hide & Seek weights, simulator source, episodes and saved trajectories."""

import csv
import json
import sys
from functools import partial
from pathlib import Path

import torch

from agon.policy import KINDS
from hide.game import ACTIONS, HIDER_VERSION, HIDERS, LIMIT, SEEKERS, VERSION
from hide.learn import checkpoints, evaluate, load
from hide.report import SOURCES, digest, metrics
from scripts.import_tank import install


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def validate(root, m, hiding=False):
    torch.set_num_threads(1)
    steps = m["steps"]
    if (
        m["game"],
        m["role"],
        m["kinds"],
        m["checkpoints"],
        m["actions"],
        m["seekers" if hiding else "hiders"],
        m["limit"],
    ) != (
        HIDER_VERSION if hiding else VERSION,
        "hider" if hiding else "seeker",
        list(KINDS),
        checkpoints(steps),
        list(ACTIONS),
        list(SEEKERS if hiding else HIDERS),
        LIMIT,
    ):
        raise ValueError("Invalid role or manifest")
    # The original seeker releases and the first hider run predate the
    # training-only practice starts. Their
    # manifests pin every source and weight hash, verified during extraction.
    original = digest(root / "manifest.json") in {
        "037fb6d0fe608c4da2cf3cdc28df0450fbe8fb07f1ec3d29c6ff88670310615c",
        "3a0d6c76784f38fded5a3f9be1c6b4f22ed35697fcda62533cbee5a39aae1e2b",
        "88f653ba7c5a9e89b15e8ec8c5bfca35cde511236f0efcaa87ad0231c5275a2c",
        "7dc6a9b12518004b129401da76696a6d1997053a9cf0f98152f4756fc47d63e2",
    }
    for rel in SOURCES:
        if original and rel in {
            "hide/learn.py",
            "hide/game.py",
            "hide/report.py",
            "hide/arena.cpp",
            "hide/pursuit.cpp",
        }:
            continue
        if (root / "source" / rel).read_text().strip() != Path(rel).read_text().strip():
            raise ValueError("Training source mismatch " + rel)
    for kind in KINDS:
        for step in m["checkpoints"]:
            net = load(root, kind, step, hiding)
            if not all(torch.isfinite(p).all() for p in net.parameters()):
                raise ValueError("Nonfinite weights")
            if step in (0, steps // 2, steps):
                for delay in (2, 10):
                    saved = json.loads(
                        (root / kind / f"replay-{delay}-{step}.json").read_text()
                    )
                    actual = evaluate(net, [466], delay, record=True, hiding=hiding)
                    if any(
                        saved[k] != actual[k] for k in ("frames", "prep", "result")
                    ) or [d["action"] for d in saved["decisions"]] != [
                        d["action"] for d in actual["decisions"]
                    ]:
                        raise ValueError(f"Replay mismatch {kind} {step} {delay}")
        saved = torch.load(
            root / kind / "resume.pt", weights_only=True, map_location="cpu"
        )
        if (
            saved["step"] != steps
            or saved["config"]["seed"] != m["seed"]
            or not all(
                torch.equal(saved["weights"][k], p) for k, p in net.state_dict().items()
            )
        ):
            raise ValueError("Resume state mismatch")
        if int(read(root / kind / "training.csv")[-1]["step"]) != steps:
            raise ValueError("Missing training log")
    keys = ("kind", "step", "delay", "reset")
    groups = {}
    for r in read(root / "episodes.csv"):
        key = tuple(r[k] for k in keys)
        groups.setdefault(key, []).append(
            {k: float(v) for k, v in r.items() if k not in ("kind", "opponent")}
        )
    if len(groups) != 36:
        raise ValueError("Incomplete study")
    for r in read(root / "summary.csv"):
        group = groups.pop(tuple(r[k] for k in keys))
        if [a["seed"] for a in group] != list(range(410000, 410000 + m["n"])) or any(
            v != (float(r[k]) if r[k] else None) for k, v in metrics(group).items()
        ):
            raise ValueError("Evaluation mismatch")
    if groups:
        raise ValueError("Missing results")


if __name__ == "__main__":
    if "--hider" in sys.argv:
        install(
            Path("runs/flee-download/AGON-Flee.zip"),
            Path("runs/flee"),
            partial(validate, hiding=True),
        )
    else:
        install(Path("runs/hide-download/AGON-Hide.zip"), Path("runs/hide"), validate)
