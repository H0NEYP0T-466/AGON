"""Train, score and package the Velocity experiment without external datasets."""

import argparse
import csv
import hashlib
import json
import shutil
import time
import zipfile
from pathlib import Path

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .policy import KINDS, Policy
from .train import append, evaluate, train
from .velocity import ACTIONS, FEATURES, VERSION

COLORS = ["#007581", "#c04b17", "#6641c6", "#4d5a6d"]


def model_at(path, kind, step):
    data = torch.load(path, map_location="cpu", weights_only=True)
    c = data["config"]
    if (c["game"], c["kind"], data["step"], c["features"], list(c["actions"])) != (
        VERSION,
        kind,
        step,
        FEATURES,
        list(ACTIONS),
    ):
        raise ValueError(f"Incompatible checkpoint {path}")
    net = Policy(kind)
    net.load_state_dict(data["weights"])
    return net.eval()


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def assess(root, kind, steps, n):
    folder = root / kind
    cfg = json.loads((folder / "config.json").read_text())
    summary = []
    for step in (0, steps // 2, steps):
        net = model_at(folder / f"{step}.pt", kind, step)
        for hard in (False, True):
            start = time.perf_counter()
            rows = evaluate(net, np.arange(410000, 410000 + n), hard)
            seconds = time.perf_counter() - start
            append(
                root / "episodes.csv", [dict(kind=kind, step=step, **r) for r in rows]
            )

            def avg(k, rows=rows):
                return float(np.mean([r[k] for r in rows]))

            lap_times = [r["steps"] for r in rows if r["lap"]]
            summary.append(
                dict(
                    kind=kind,
                    step=step,
                    difficulty="hard" if hard else "standard",
                    episodes=n,
                    parameters=cfg["parameters"],
                    reward=avg("score"),
                    progress=avg("progress"),
                    lap_rate=avg("lap"),
                    crash_rate=avg("crash"),
                    timeout_rate=avg("timeout"),
                    lap_steps=float(np.mean(lap_times)) if lap_times else None,
                    evaluation_seconds=seconds,
                )
            )
        replay = evaluate(net, [466], record=True)
        (folder / f"replay_{step}.json").write_text(json.dumps(replay))
    append(root / "summary.csv", summary)
    print(kind, "held-out final", summary[-2:], flush=True)


def figures(root, kinds, steps):
    target = root / "plots"
    target.mkdir(exist_ok=True)

    def finish(fig, key):
        fig.tight_layout()
        for fmt in ("png", "pdf"):
            fig.savefig(target / f"{key}.{fmt}", dpi=220, bbox_inches="tight")
        plt.close(fig)

    for name, groups in [
        (
            "learning",
            [
                ("reward", "Mean return"),
                ("progress", "Lap progress"),
                ("lap_rate", "Completion fraction"),
                ("crash_rate", "Crash fraction"),
            ],
        ),
        (
            "ppo",
            [
                ("policy_loss", "Policy loss"),
                ("value_loss", "Value loss"),
                ("entropy", "Action entropy (nats)"),
                ("approx_kl", "Approximate KL"),
            ],
        ),
        (
            "compute",
            [
                ("steps_per_second", "Steps / second"),
                ("gradient_norm", "Gradient norm before clipping"),
                ("clip_fraction", "Clipping fraction"),
                ("lr", "Learning rate"),
            ],
        ),
    ]:
        fig, axes = plt.subplots(2, 2, figsize=(12, 7))
        for k, c in zip(kinds, COLORS):
            rows = read(root / k / "training.csv")
            for (metric, label), ax in zip(groups, axes.flat):
                vals = [float(r[metric] or "nan") for r in rows]
                ax.plot(
                    [int(r["step"]) / 1000 for r in rows],
                    vals,
                    color=c,
                    label=k,
                    lw=1.35,
                )
                ax.set(ylabel=label, xlabel="Environment steps (thousands)")
                ax.grid(alpha=0.18)
        axes[0, 0].legend(fontsize=8)
        fig.suptitle("AGON  /  Velocity     •     Training updates")
        finish(fig, name)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for k, c in zip(kinds, COLORS):
        rows = read(root / k / "validation.csv")
        x = sorted(set(int(r["step"]) for r in rows))
        for metric, ax, title in zip(
            ["score", "lap"], axes, ["Return", "Lap completion"]
        ):
            ax.plot(
                np.array(x) / 1000,
                [
                    np.mean([float(r[metric]) for r in rows if int(r["step"]) == v])
                    for v in x
                ],
                ".-",
                label=k,
                color=c,
            )
            ax.set(ylabel=title, xlabel="Environment steps (thousands)")
            ax.grid(alpha=0.2)
    axes[0].legend()
    fig.suptitle("Velocity  /  Validation • 32 fixed tracks per checkpoint")
    finish(fig, "validation")
    rows = read(root / "summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for ax, d in zip(axes, ["standard", "hard"]):
        for i, (k, c) in enumerate(zip(kinds, COLORS)):
            vals = [
                float(r["lap_rate"]) * 100
                for r in rows
                if r["kind"] == k and r["difficulty"] == d
            ]
            ax.bar(
                np.arange(3) + (i - (len(kinds) - 1) / 2) * 0.2,
                vals,
                0.19,
                label=k,
                color=c,
            )
        ax.set(ylim=(0, 110), title=d.title(), ylabel="Lap completion (%)")
        ax.set_xticks([0, 1, 2], ["Initial", "Halfway", "Final"])
    axes[0].legend(fontsize=8)
    fig.suptitle("Velocity  /  Unseen circuits • greedy evaluation")
    finish(fig, "benchmark")
    fig, axes = plt.subplots(
        len(kinds), 3, figsize=(12, 2.5 * len(kinds)), squeeze=False
    )
    for i, k in enumerate(kinds):
        for j, s in enumerate([0, steps // 2, steps]):
            replay = json.loads((root / k / f"replay_{s}.json").read_text())
            geo = replay["track"]
            r = np.array(geo["radii"])
            theta = np.arange(len(r)) * 2 * np.pi / len(r)
            ax = axes[i, j]
            for side in [-1, 1]:
                edge = r + side * geo["width"]
                ax.plot(
                    edge * geo["stretch"] * np.cos(theta),
                    edge * np.sin(theta),
                    color="#9baab7",
                )
            x, y = np.array(replay["frames"])[:, :2].T
            ax.plot(x, y, c=COLORS[i], lw=2)
            ax.scatter(x[-1], y[-1], s=30, c=COLORS[i])
            ax.set_title(f"{k}   /   {s:,} steps", fontsize=10)
            ax.axis("equal")
            ax.invert_yaxis()
            ax.axis("off")
    fig.suptitle("AGON  /  Demo circuit 466 • paths and final positions")
    finish(fig, "trajectories")


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def experiment(
    root, steps=2000000, seed=466, kinds=KINDS, n=100, device="cpu", resume=False
):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    src = root / "source" / "agon"
    src.mkdir(parents=True, exist_ok=True)
    for f in Path(__file__).parent.glob("*.py"):
        if resume and (src / f.name).exists() and digest(src / f.name) != digest(f):
            raise ValueError("Cannot resume with changed source")
        shutil.copyfile(f, src / f.name)
    start = time.perf_counter()
    for kind in kinds:
        train(
            root,
            kind,
            steps,
            seed,
            device,
            resume and (root / kind / "resume.pt").exists(),
        )
    for key in ["summary.csv", "episodes.csv"]:
        (root / key).unlink(missing_ok=True)
    for kind in kinds:
        assess(root, kind, steps, n)
    figures(root, kinds, steps)
    meta = dict(
        game=VERSION,
        checkpoints=sorted(
            {int(row["step"]) for row in read(root / kinds[0] / "validation.csv")}
        ),
        steps=steps,
        seed=seed,
        kinds=list(kinds),
        test_episodes=n,
        device=device,
        elapsed_s=time.perf_counter() - start,
        actions=ACTIONS,
        protocol="PPO, greedy evaluation, 410000 onward, same layouts per difficulty",
        origin="Kaggle" if Path("/kaggle/working").is_dir() else "Local",
    )
    (
        root / "README.txt"
    ).write_text("""AGON / Velocity | One training seed per archive. Report across-track variation separately from across-run uncertainty.
summary.csv contains held-out results. episodes.csv contains every test episode. Lap times are in decisions, finishers only.
Each policy folder has config, training updates, validation episodes, numbered step weights, best validation weights, latest resume and three demo replays.
A blank training reward means no episode ended in this update. All reports use actual step numbers, never best as final.
Plots are supplied as PNG and vector PDF. Source is embedded under source/agon. Run python -m agon.experiment --help there from source/.
Resume at a saved update boundary with fresh episodes. See manifest.json for provenance and SHA-256 checksums.
""")
    meta["files"] = {
        str(f.relative_to(root)): digest(f)
        for f in sorted(root.rglob("*"))
        if f.is_file() and f.name != "manifest.json"
    }
    (root / "manifest.json").write_text(json.dumps(meta, indent=2))
    out = root.parent / (root.name + ".zip")
    with zipfile.ZipFile(
        out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3
    ) as z:
        for name in [*meta["files"], "manifest.json"]:
            z.write(root / name, name)
    with zipfile.ZipFile(out) as z:
        assert z.testzip() is None
    print("Completed archive:", out, out.stat().st_size, "bytes", flush=True)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="runs/velocity")
    p.add_argument("--steps", type=int, default=2000000)
    p.add_argument("--seed", type=int, default=466)
    p.add_argument("--kinds", nargs="+", choices=KINDS, default=KINDS)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--resume", action="store_true")
    torch.set_num_threads(1)
    experiment(**vars(p.parse_args()))
