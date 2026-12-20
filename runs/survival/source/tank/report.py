"""Matched tests, head-to-head fixtures and portable training evidence."""

import csv
import hashlib
import json
import platform
import shutil
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib.pyplot as plt
import numpy as np
import torch

from .learn import ACTIONS, KINDS, LIMIT, VERSION, checkpoints, load, matches, train

SOURCES = (
    "agon/__init__.py",
    "agon/velocity.py",
    "agon/train.py",
    "agon/policy.py",
    "tank/__init__.py",
    "tank/env.py",
    "tank/arena.cpp",
    "tank/tracking.py",
    "tank/learn.py",
    "tank/report.py",
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def aggregate(rows):
    counts = [sum(r["outcome"] == i for r in rows) for i in (1, 2, 3)]
    return dict(
        n=len(rows),
        wins=counts[0],
        losses=counts[1],
        draws=counts[2],
        ticks=round(float(np.mean([r["ticks"] for r in rows])), 2),
        shots=sum(r["shots"] for r in rows),
        hits=sum(r["hits"] for r in rows),
        direct_wins=sum(int(r["outcome"] == 1 and r["direct"]) for r in rows),
        close_wins=sum(
            int(r["outcome"] == 1 and r["direct"] and r["hit_range"] <= 165)
            for r in rows
        ),
        closest=round(float(np.mean([r["closest"] for r in rows])), 2),
        reward=round(float(np.mean([r["score"] for r in rows])), 3),
    )


def plots(root, summary, steps):
    colors = ["#0787bd", "#db5a29", "#8c5cd6", "#709b12"]

    def finish(fig, name):
        fig.tight_layout()
        for suffix in ("png", "pdf"):
            fig.savefig(root / f"{name}.{suffix}", dpi=180)
        plt.close(fig)

    for name, metrics in [
        ("learning", ["reward", "entropy", "value_loss", "approx_kl"]),
        ("compute", ["seconds", "gradient_norm", "rollout_s", "update_s"]),
    ]:
        fig, axes = plt.subplots(2, 2, figsize=(11, 7))
        for k, color in zip(KINDS, colors):
            rows = read(root / k / "training.csv")
            for ax, key in zip(axes.flat, metrics):
                ax.plot(
                    [int(r["step"]) / 1000 for r in rows],
                    [float(r[key] or "nan") for r in rows],
                    label=k,
                    color=color,
                )
                ax.set(ylabel=key.replace("_", " "), xlabel="Decisions (thousands)")
                ax.grid(alpha=0.2)
        axes.flat[0].legend(fontsize=8)
        finish(fig, name)
    for name, forget in [("benchmark", False), ("history", True)]:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
        for m, ax in enumerate(axes):
            for j, label in enumerate(
                ["Normal", "Repeated current frame"] if forget else ["Standard", "Hard"]
            ):
                rates = []
                for k in KINDS:
                    row = next(
                        r
                        for r in summary
                        if r["step"] == steps
                        and r["kind"] == k
                        and r["battle"] == m
                        and r["hard"] == (1 if forget else j)
                        and r["reset"] == (j if forget else 0)
                    )
                    rates.append(100 * row["wins"] / row["n"])
                ax.bar(np.arange(4) + (0.36 * j - 0.18), rates, 0.36, label=label)
            ax.set_xticks(np.arange(4), KINDS)
            ax.set_ylim(0, 110)
            ax.set_ylabel("Wins (%)" if m else "Survived (%)")
            ax.legend(fontsize=8)
        fig.suptitle(
            "Tank Arena · "
            + ("History sensitivity on hard maps" if forget else "Final checkpoint")
        )
        finish(fig, name)


def report(root, steps, seed, n=100, origin="Local", elapsed=None):
    root = Path(root)
    summary = []
    episodes = []
    duels = []
    games = []
    seeds = np.arange(410000, 410000 + n)
    for kind in [*KINDS, "Idle", "Random"]:
        trained = kind in KINDS
        for step in [0, steps // 2, steps] if trained else [-1]:
            net = load(root, kind, step) if trained else kind
            for battle in (0, 1):
                if trained:
                    replay = matches(net, [466], battle, record=True)
                    (root / kind / f"replay-{battle}-{step}.json").write_text(
                        json.dumps(replay, separators=(",", ":"))
                    )
                for hard in (0, 1):
                    for reset in [0, 1] if hard and step == steps else [0]:
                        meta = dict(
                            kind=kind, step=step, battle=battle, hard=hard, reset=reset
                        )
                        rows = matches(net, seeds, battle, hard, forget=reset)
                        summary.append(dict(**meta, **aggregate(rows)))
                        episodes.extend(dict(**meta, **r) for r in rows)
        print("Tested", kind, flush=True)
    for left in KINDS[:3]:
        for right in KINDS[:3]:
            if left == right:
                continue
            rows = matches(
                load(root, left, steps),
                np.arange(450000, 450000 + n),
                True,
                other=load(root, right, steps),
            )
            duels.append(dict(left=left, right=right, **aggregate(rows)))
            games.extend(dict(left=left, right=right, **r) for r in rows)
    for name, data in [
        ("summary", summary),
        ("episodes", episodes),
        ("duels", duels),
        ("games", games),
    ]:
        write(root / f"{name}.csv", data)
    plots(root, summary, steps)
    for rel in SOURCES:
        dst = root / "source" / rel
        dst.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(rel, dst)
    config = json.loads((root / "RNN/config.json").read_text())
    meta = dict(
        game=VERSION,
        origin=origin,
        seed=seed,
        steps=steps,
        kinds=list(KINDS),
        actions=ACTIONS,
        checkpoints=checkpoints(steps),
        limit=LIMIT,
        n=n,
        device=config["device"],
        hardware=torch.cuda.get_device_name() if config["device"] == "cuda" else "CPU",
        torch=str(torch.__version__),
        numpy=np.__version__,
        python=platform.python_version(),
        elapsed=elapsed,
    )
    meta["files"] = {
        str(f.relative_to(root)): digest(f)
        for f in root.rglob("*")
        if f.is_file() and f.name != "manifest.json"
    }
    (root / "manifest.json").write_text(json.dumps(meta, indent=2))
    dest = root.with_suffix(".zip")
    with ZipFile(dest, "w", ZIP_DEFLATED) as z:
        for name in [*meta["files"], "manifest.json"]:
            z.write(root / name, name)
    print("Exported", dest, flush=True)


def experiment(path, steps, seed, device, resume=False, n=100):
    root = Path(path)
    start = time.perf_counter()
    torch.set_num_threads(1)
    for kind in KINDS:
        train(root, kind, steps, seed, device, resume)
    report(
        root,
        steps,
        seed,
        n,
        "Kaggle" if Path("/kaggle/working").exists() else "Local",
        time.perf_counter() - start,
    )

