"""Assemble matched final results for the two downloaded experiments."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt


def comparison():
    rows = []
    labels = []
    models = None
    seeds = None
    for name, device in (("velocity", "T4"), ("velocity-cpu", "CPU")):
        root = Path("runs") / name
        info = json.loads((root / "manifest.json").read_text())
        with (root / "episodes.csv").open() as f:
            data = [
                row for row in csv.DictReader(f) if int(row["step"]) == info["steps"]
            ]
        if models is None:
            models = info["kinds"]
        assert models == info["kinds"] and info["steps"] == 2_000_000
        labels.append(f"Seed {info['seed']} · {device}")
        for model in models:
            for hard in (0, 1):
                part = [
                    r for r in data if r["kind"] == model and int(r["hard"]) == hard
                ]
                layout = {int(r["seed"]) for r in part}
                if seeds is None:
                    seeds = layout
                assert layout == seeds and len(part) == len(layout) == 100
                rows.append(
                    {
                        "training_seed": info["seed"],
                        "device": device,
                        "model": model,
                        "difficulty": "hard" if hard else "standard",
                        "finished": sum(int(r["lap"]) for r in part),
                        "total": len(part),
                    }
                )

    out = Path("runs/comparison")
    out.mkdir(exist_ok=True)
    with (out / "final.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fig, ax = plt.subplots(figsize=(12, 6.75))
    fig.subplots_adjust(left=0.16, right=0.965, top=0.75, bottom=0.19)
    fig.text(
        0.04,
        0.9,
        "Velocity   /   Lap finishes on 100 hard tracks",
        fontsize=23,
        weight="bold",
        color="#152840",
    )
    fig.text(
        0.04,
        0.84,
        "Final PPO policies after 2 million decisions each  ·  Same test circuits for both runs",
        fontsize=13,
        color="#415575",
    )
    hard_counts = [r["finished"] for r in rows if r["difficulty"] == "hard"]
    for index, (label, color) in enumerate(zip(labels, ["#086998", "#b14320"])):
        bars = ax.barh(
            [i + (index - 0.5) * 0.35 for i in range(len(models))],
            hard_counts[index * len(models) : (index + 1) * len(models)],
            height=0.30,
            label=label,
            color=color,
        )
        ax.bar_label(
            bars,
            label_type="edge",
            padding=-29,
            fontsize=12,
            weight="bold",
            color="white",
        )
    ax.set_yticks(range(len(models)), models, fontsize=13)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#d1dce8")
    ax.tick_params(length=0, pad=10)
    ax.legend(
        ncols=2, loc="lower right", bbox_to_anchor=(1, 0.99), frameon=False, fontsize=12
    )
    fig.text(
        0.04,
        0.045,
        "All models finished 100/100 standard tracks. Training seed and hardware changed together.",
        fontsize=12,
        color="#415575",
    )
    for fmt in ("png", "pdf"):
        fig.savefig(out / f"hard-tracks.{fmt}", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    comparison()
