"""Kaggle archive, matched delay study, and saved spectator recordings."""

import hashlib
import json
import shutil
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from agon.policy import KINDS
from agon.train import append

from .game import ACTIONS, HIDER_VERSION, HIDERS, HZ, LIMIT, SEEKERS, VERSION
from .learn import SEED, STEPS, checkpoints, evaluate, load, train

SOURCES = (
    "agon/__init__.py",
    "agon/velocity.py",
    "agon/train.py",
    "agon/policy.py",
    "hide/__init__.py",
    "hide/game.py",
    "hide/world.cpp",
    "hide/pursuit.cpp",
    "hide/arena.cpp",
    "hide/learn.py",
    "hide/report.py",
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def metrics(rows):
    wins = [r["ticks"] for r in rows if r["caught"]]
    returns = sum(r["returns"] for r in rows)
    return {
        "n": len(rows),
        "captures": len(wins),
        **(
            {
                "escapes": sum(r["escaped"] for r in rows),
                "hidden_pct": round(
                    100
                    * (
                        1
                        - sum(r["exposed"] for r in rows)
                        / sum(r["ticks"] for r in rows)
                    ),
                    3,
                ),
            }
            if "escaped" in rows[0]
            else {}
        ),
        "tag_ticks": round(float(np.mean(wins)), 3) if wins else None,
        "returns": returns,
        "reacquire_ticks": round(sum(r["total_gap"] for r in rows) / returns, 3)
        if returns
        else None,
        "mean_reward": round(float(np.mean([r["reward"] for r in rows])), 4),
        "mean_ticks": round(float(np.mean([r["ticks"] for r in rows])), 3),
    }


def report(root, device, steps, seed, n, elapsed, hiding=False):
    opponents = SEEKERS if hiding else HIDERS
    import csv

    root = Path(root)
    summary = []
    episodes = []
    profiles = []
    seeds = np.arange(410000, 410000 + n)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.7))
    for kind in [*KINDS, "Random", "Wait"]:
        trained = kind in KINDS
        if trained:
            with (root / kind / "validation.csv").open() as f:
                vals = list(csv.DictReader(f))
            for delay in (2, 10):
                data = [r for r in vals if int(r["delay"]) == delay]
                axes[int(delay == 10)].plot(
                    [int(r["step"]) / 1000 for r in data],
                    [100 * float(r["escape" if hiding else "capture"]) for r in data],
                    label=kind,
                    marker=".",
                )
        for step in [0, steps // 2, steps] if trained else [-1]:
            net = load(root, kind, step, hiding) if trained else kind
            for delay in [2, 10]:
                if trained:
                    replay = evaluate(net, [466], delay, record=True, hiding=hiding)
                    (root / kind / f"replay-{delay}-{step}.json").write_text(
                        json.dumps(replay, separators=(",", ":"))
                    )
                for reset in [0, 1] if step == steps else [0]:
                    key = {"kind": kind, "step": step, "delay": delay, "reset": reset}
                    start = time.perf_counter()
                    rows = evaluate(net, seeds, delay, forget=reset, hiding=hiding)
                    seconds = time.perf_counter() - start
                    summary.append(
                        dict(**key, **metrics(rows), batch_seconds=round(seconds, 5))
                    )
                    episodes.extend(
                        dict(kind=kind, step=step, reset=reset, **r) for r in rows
                    )
                    if step == steps and reset == 0:
                        for op in opponents:
                            group = [r for r in rows if r["opponent"] == op]
                            if group:
                                profiles.append(
                                    dict(**key, opponent=op, **metrics(group))
                                )
                        print(key, metrics(rows), flush=True)
    for i, ax in enumerate(axes):
        ax.set(
            title=f"{[2, 10][i]} ticks behind shutter",
            ylabel="Escaped (%)" if hiding else "Captured (%)",
            xlabel="Training decisions (thousands)",
            ylim=(0, 105),
        )
        ax.grid(alpha=0.22)
        ax.legend()
    fig.suptitle("Hide & Seek · PPO validation, 64 paired layouts")
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(root / ("learning." + ext), dpi=180)
    plt.close(fig)
    for name, rows in [
        ("summary", summary),
        ("episodes", episodes),
        ("opponents", profiles),
    ]:
        path = root / (name + ".csv")
        path.unlink(missing_ok=True)
        append(path, rows)
    for rel in SOURCES:
        dst = root / "source" / rel
        dst.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(rel, dst)
    meta = {
        "game": HIDER_VERSION if hiding else VERSION,
        "role": "hider" if hiding else "seeker",
        "seed": seed,
        "steps": steps,
        "n": n,
        "checkpoints": checkpoints(steps),
        "kinds": list(KINDS),
        "actions": ACTIONS,
        ("seekers" if hiding else "hiders"): opponents,
        "hz": HZ,
        "limit": LIMIT,
        "elapsed": round(elapsed, 2),
        "hardware": torch.cuda.get_device_name() if device == "cuda" else "CPU",
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "train": [1000, 349999],
        "validation": [360000, 360063],
        "test": [410000, 410000 + n - 1],
    }
    meta["files"] = {
        str(p.relative_to(root)): digest(p)
        for p in root.rglob("*")
        if p.is_file() and p.name != "manifest.json"
    }
    (root / "manifest.json").write_text(json.dumps(meta, indent=2))
    shutil.make_archive(str(root), "zip", root)


def experiment(
    root, device="cpu", steps=STEPS, seed=SEED, n=100, resume=False, hiding=False
):
    torch.set_num_threads(1)
    start = time.perf_counter()
    for k in KINDS:
        train(root, k, device, steps, seed, resume, hiding)
    report(root, device, steps, seed, n, time.perf_counter() - start, hiding)

